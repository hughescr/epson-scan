//! The hosted readers: one Claude Code CLI process per image, in scand's
//! stripped-down setup (`scand::reader::claude`, DESIGN.md "Language-model
//! access"):
//!
//! ```text
//! claude -p --model <model> --effort low --tools "" --strict-mcp-config \
//!   --setting-sources "" --disable-slash-commands --no-session-persistence \
//!   --system-prompt <SYSTEM> --input-format stream-json \
//!   --output-format stream-json --verbose
//! ```
//!
//! One stdin line holds the image and the [`PROMPT`](crate::prompt::PROMPT)
//! as one user message. The Claude models go to Anthropic and the OpenAI
//! models (`luna`, `terra`, `sol`) to OpenAI, both through the local proxy
//! named by `ANTHROPIC_BASE_URL`, which the child inherits. This is scand's own
//! mechanism; it is reimplemented here only to read what scand's reader drops:
//! the model id the CLI reports, the stop reason, and the token counts.
//!
//! The child's environment is this process's, minus the variables that mark a
//! nested Claude Code session, plus the switches that turn off the CLI's
//! telemetry, error reporting and other non-essential traffic, so the request
//! to the model is the only thing that carries the image.
//!
//! Each call runs in its own process group; when it ends, by answer, error or
//! deadline, the whole group is killed and then the child is reaped (the group
//! is never signalled after its leader is reaped).

use std::ffi::OsString;
use std::io::{BufRead, BufReader, Read, Write};
use std::os::unix::process::CommandExt;
use std::process::{Child, Command, Stdio};
use std::sync::mpsc;
use std::thread;
use std::time::{Duration, Instant};

use base64::Engine as _;
use base64::engine::general_purpose::STANDARD;
use serde_json::{Value, json};

use crate::prompt::{PROMPT, SYSTEM};
use crate::store::Usage;

/// How one image's call ended.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Outcome {
    /// The model's text (possibly empty).
    Text(String),
    /// The model declined; the class says how it was seen (`stop_refusal`,
    /// `reply_refusal`). The reply, if any, is kept as the raw output.
    Refused { class: String, text: String },
    /// The call failed; a short class, no text.
    Failed(String),
    /// The deadline passed.
    Timeout,
}

/// One call.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Call {
    pub outcome: Outcome,
    pub usage: Option<Usage>,
    /// The model id the CLI reported in its init message.
    pub model: Option<String>,
    pub elapsed: Duration,
}

/// Something that reads one image (a band or a whole page).
pub trait TileReader: Send + Sync {
    /// The reader's short name (`haiku`, `luna`, ...): its folder and log name.
    fn name(&self) -> &str;
    /// Whether the reader goes to OpenAI (for the Codex quota stop).
    fn is_openai(&self) -> bool {
        false
    }
    fn read(&self, png: &[u8]) -> Call;
}

/// Variables that make the child think it is nested in this session.
const DROPPED_ENV: [&str; 9] = [
    "CLAUDECODE",
    "CLAUDE_EFFORT",
    "CLAUDE_CODE_ENTRYPOINT",
    "CLAUDE_CODE_SESSION_ID",
    "CLAUDE_CODE_CHILD_SESSION",
    "CLAUDE_CODE_MESSAGING_SOCKET",
    "CLAUDE_CODE_SESSION_ATTENDED",
    "CLAUDE_CODE_CHILD_NOTES_DIR",
    "CLAUDE_PID",
];

/// Switches that keep the CLI from sending anything but the model request.
const QUIET_ENV: [(&str, &str); 4] = [
    ("CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC", "1"),
    ("DISABLE_TELEMETRY", "1"),
    ("DISABLE_ERROR_REPORTING", "1"),
    ("DISABLE_AUTOUPDATER", "1"),
];

/// The longest stdout line accepted, and the most stdout in all, in bytes.
const MAX_LINE: usize = 32 << 20;
const MAX_OUTPUT: usize = 64 << 20;

/// A hosted reader through the Claude Code CLI.
#[derive(Debug, Clone)]
pub struct CliReader {
    pub name: String,
    pub model: String,
    pub program: OsString,
    pub timeout: Duration,
    pub openai: bool,
}

impl CliReader {
    pub fn new(name: &str, model: &str, program: OsString, timeout: Duration, openai: bool) -> Self {
        Self { name: name.to_owned(), model: model.to_owned(), program, timeout, openai }
    }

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
            SYSTEM,
            "--input-format",
            "stream-json",
            "--output-format",
            "stream-json",
            "--verbose",
        ]
    }
}

/// The one stdin line: the image, then the instruction.
pub fn request_line(png: &[u8]) -> String {
    let mut line = json!({
        "type": "user",
        "message": {
            "role": "user",
            "content": [
                {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": STANDARD.encode(png)}},
                {"type": "text", "text": PROMPT},
            ],
        },
    })
    .to_string();
    line.push('\n');
    line
}

/// What the stdout reader found.
#[derive(Debug, Default)]
struct Parsed {
    model: Option<String>,
    result: Option<Value>,
    too_large: bool,
}

fn parse_stdout(stdout: impl Read) -> Parsed {
    let mut out = Parsed::default();
    let mut reader = BufReader::with_capacity(1 << 16, stdout);
    let mut line = Vec::new();
    let mut total = 0;
    loop {
        line.clear();
        match reader.by_ref().take(MAX_LINE as u64 + 1).read_until(b'\n', &mut line) {
            Ok(0) | Err(_) => return out,
            Ok(n) => {
                total += n;
                if n > MAX_LINE || total > MAX_OUTPUT {
                    out.too_large = true;
                    return out;
                }
            }
        }
        let Ok(v) = serde_json::from_slice::<Value>(&line) else { continue };
        match v.get("type").and_then(Value::as_str) {
            Some("system") if v.get("subtype").and_then(Value::as_str) == Some("init") => {
                out.model = v.get("model").and_then(Value::as_str).map(str::to_owned);
            }
            Some("result") => {
                out.result = Some(v);
                return out;
            }
            _ => {}
        }
    }
}

/// Usage of a result message.
pub fn usage_of(result: &Value) -> Option<Usage> {
    let u = result.get("usage")?;
    let n = |k: &str| u.get(k).and_then(Value::as_u64).unwrap_or(0);
    Some(Usage {
        input: n("input_tokens"),
        cache_creation: n("cache_creation_input_tokens"),
        cache_read: n("cache_read_input_tokens"),
        output: n("output_tokens"),
    })
}

/// Openings of a reply that declines instead of transcribing.
const REFUSAL_OPENINGS: [&str; 10] = [
    "i can't",
    "i cannot",
    "i can not",
    "i'm unable",
    "i am unable",
    "i'm not able",
    "i won't",
    "i will not",
    "i'm sorry",
    "sorry,",
];

/// The longest reply that is checked for a refusal opening: a refusal is a
/// sentence or two, a transcription that starts with "I cannot" is a page.
pub const REFUSAL_MAX_CHARS: usize = 400;

/// Whether a reply reads as a refusal: short, and opening with a refusal.
pub fn looks_refused(text: &str) -> bool {
    let t = text.trim().trim_start_matches(['"', '\'', '*']).to_lowercase().replace('\u{2019}', "'");
    t.chars().count() <= REFUSAL_MAX_CHARS && REFUSAL_OPENINGS.iter().any(|o| t.starts_with(o))
}

/// The outcome of a result message.
pub fn classify(result: &Value) -> Outcome {
    let text = result.get("result").and_then(Value::as_str);
    let failed = result.get("is_error").and_then(Value::as_bool) == Some(true)
        || result.get("subtype").and_then(Value::as_str) != Some("success");
    let stop = result.get("stop_reason").and_then(Value::as_str).unwrap_or("");
    if stop == "refusal" {
        return Outcome::Refused { class: "stop_refusal".into(), text: text.unwrap_or("").to_owned() };
    }
    if failed {
        let status = result.get("api_error_status").and_then(Value::as_u64);
        // The CLI's own short codes only (never its message, which may quote
        // the model's reply).
        let code = |key: &str| {
            result
                .get(key)
                .and_then(Value::as_str)
                .filter(|v| v.len() <= 40 && v.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_'))
                .unwrap_or("-")
                .to_owned()
        };
        return Outcome::Failed(
            status.map_or_else(|| format!("cli_error:{}:{}", code("subtype"), code("stop_reason")), |s| format!("api_error_{s}")),
        );
    }
    if stop == "max_tokens" || stop == "model_context_window_exceeded" {
        return Outcome::Failed(format!("truncated_{stop}"));
    }
    match text {
        None => Outcome::Failed("no_result_text".into()),
        Some(t) if looks_refused(t) => Outcome::Refused { class: "reply_refusal".into(), text: t.to_owned() },
        Some(t) => Outcome::Text(t.to_owned()),
    }
}

impl TileReader for CliReader {
    fn name(&self) -> &str {
        &self.name
    }

    fn is_openai(&self) -> bool {
        self.openai
    }

    fn read(&self, png: &[u8]) -> Call {
        let started = Instant::now();
        let deadline = started + self.timeout;
        let request = request_line(png);
        let mut command = Command::new(&self.program);
        command.args(self.arguments()).process_group(0).stdin(Stdio::piped()).stdout(Stdio::piped()).stderr(Stdio::piped());
        for k in DROPPED_ENV {
            command.env_remove(k);
        }
        for (k, v) in QUIET_ENV {
            command.env(k, v);
        }
        let failed = |class: &str| Call {
            outcome: Outcome::Failed(class.to_owned()),
            usage: None,
            model: None,
            elapsed: started.elapsed(),
        };
        let Ok(mut child) = command.spawn() else { return failed("spawn") };
        let (Some(mut stdin), Some(stdout), Some(mut stderr)) = (child.stdin.take(), child.stdout.take(), child.stderr.take())
        else {
            finish(&mut child);
            return failed("spawn");
        };
        thread::spawn(move || {
            let _ = stdin.write_all(request.as_bytes());
        });
        // Drained to the end so a chatty child never blocks; nothing is kept.
        thread::spawn(move || {
            let _ = std::io::copy(&mut stderr, &mut std::io::sink());
        });
        let (tx, rx) = mpsc::channel();
        thread::spawn(move || {
            let _ = tx.send(parse_stdout(stdout));
        });
        let waited = rx.recv_timeout(deadline.saturating_duration_since(Instant::now()));
        finish(&mut child);
        let elapsed = started.elapsed();
        match waited {
            Err(_) => Call { outcome: Outcome::Timeout, usage: None, model: None, elapsed },
            Ok(parsed) => {
                let outcome = if parsed.too_large {
                    Outcome::Failed("output_too_large".into())
                } else {
                    parsed.result.as_ref().map_or_else(|| Outcome::Failed("no_result".into()), classify)
                };
                Call { usage: parsed.result.as_ref().and_then(usage_of), model: parsed.model, outcome, elapsed }
            }
        }
    }
}

/// Kill the child's process group, then reap the child. The group is
/// signalled before the leader is reaped, so its id cannot have been reused.
fn finish(child: &mut Child) {
    if let Some(pid) = rustix::process::Pid::from_raw(child.id() as i32) {
        let _ = rustix::process::kill_process_group(pid, rustix::process::Signal::KILL);
    }
    let _ = child.wait();
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::os::unix::fs::PermissionsExt;
    use std::path::PathBuf;

    fn fake_cli(tag: &str, body: &str) -> PathBuf {
        let dir = crate::testutil::temp_root(tag);
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("claude");
        std::fs::write(&path, format!("#!/bin/sh\n{body}\n")).unwrap();
        std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o755)).unwrap();
        path
    }

    fn reader(path: PathBuf, secs: u64) -> CliReader {
        CliReader::new("fake", "haiku", path.into_os_string(), Duration::from_secs(secs), false)
    }

    #[test]
    fn reads_model_text_and_usage_and_sends_the_prompt() {
        // The fake checks its stdin holds the image and the prompt's first words,
        // and that the nested-session marker was removed.
        let body = r#"read line
case "$line" in *'"media_type":"image/png"'*'Transcribe every visible character'*) ;; *) echo '{"type":"result","subtype":"success","is_error":false,"result":"BAD REQUEST"}'; exit 0;; esac
[ -n "$CLAUDECODE" ] && { echo '{"type":"result","subtype":"success","is_error":false,"result":"NESTED"}'; exit 0; }
echo 'not json'
echo '{"type":"system","subtype":"init","model":"claude-haiku-5-5"}'
printf '%s\n' '{"type":"result","subtype":"success","is_error":false,"stop_reason":"end_turn","result":"Line one\nLine two","usage":{"input_tokens":2,"cache_creation_input_tokens":4000,"cache_read_input_tokens":5,"output_tokens":9}}'"#;
        let r = reader(fake_cli("cli-ok", body), 20);
        let call = r.read(b"\x89PNG fake");
        assert_eq!(call.outcome, Outcome::Text("Line one\nLine two".into()));
        assert_eq!(call.model.as_deref(), Some("claude-haiku-5-5"));
        assert_eq!(call.usage, Some(Usage { input: 2, cache_creation: 4000, cache_read: 5, output: 9 }));
    }

    #[test]
    fn error_result_refusal_and_cut_off_are_classified() {
        let err = reader(
            fake_cli(
                "cli-err",
                r#"cat >/dev/null; echo '{"type":"result","subtype":"error_during_execution","is_error":true,"api_error_status":529}'"#,
            ),
            20,
        );
        assert_eq!(err.read(b"x").outcome, Outcome::Failed("api_error_529".into()));
        let refusal = reader(
            fake_cli(
                "cli-ref",
                r#"cat >/dev/null; echo '{"type":"result","subtype":"success","is_error":false,"stop_reason":"refusal","result":""}'"#,
            ),
            20,
        );
        assert!(matches!(refusal.read(b"x").outcome, Outcome::Refused { ref class, .. } if class == "stop_refusal"));
        let cut = reader(
            fake_cli(
                "cli-cut",
                r#"cat >/dev/null; echo '{"type":"result","subtype":"success","is_error":false,"stop_reason":"max_tokens","result":"abc"}'"#,
            ),
            20,
        );
        assert_eq!(cut.read(b"x").outcome, Outcome::Failed("truncated_max_tokens".into()));
        let coded = reader(
            fake_cli(
                "cli-coded",
                r#"cat >/dev/null; echo '{"type":"result","subtype":"error_max_turns","is_error":true,"stop_reason":"a reply, quoted"}'"#,
            ),
            20,
        );
        assert_eq!(coded.read(b"x").outcome, Outcome::Failed("cli_error:error_max_turns:-".into()));
        let silent = reader(fake_cli("cli-none", "cat >/dev/null; exit 3"), 20);
        assert_eq!(silent.read(b"x").outcome, Outcome::Failed("no_result".into()));
    }

    #[test]
    fn a_hung_cli_times_out_and_its_group_is_killed() {
        // A grandchild that holds stdout open would keep the reader thread
        // alive; the group kill ends it.
        let r = reader(fake_cli("cli-hang", "cat >/dev/null; sleep 30 & sleep 30"), 1);
        let started = Instant::now();
        let call = r.read(b"x");
        assert_eq!(call.outcome, Outcome::Timeout);
        assert!(started.elapsed() < Duration::from_secs(10));
    }

    #[test]
    fn reply_refusals_are_short_and_open_with_a_refusal() {
        assert!(looks_refused("I can\u{2019}t help with transcribing this document."));
        assert!(looks_refused("  I'm sorry, but I cannot read this."));
        assert!(!looks_refused("INVOICE\nI cannot attend the meeting"));
        assert!(looks_refused("I cannot attend the meeting"));
        let long = format!("I cannot attend. {}", "word ".repeat(200));
        assert!(!looks_refused(&long));
    }
}
