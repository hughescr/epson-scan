//! The Claude Code CLI reader against `tests/fixtures/reader/fake-claude.sh`,
//! a script that checks the exact argument vector and the shape of the stdin
//! line and then prints canned stream-json. No real model is involved.

use std::time::{Duration, Instant};

use scand::reader::claude::ClaudeReader;
use scand::reader::{ReadError, Reader};

/// Five bytes that start like a JPEG; the script expects their base64.
const IMAGE: &[u8] = b"\xff\xd8abc";

fn script() -> String {
    format!(
        "{}/tests/fixtures/reader/fake-claude.sh",
        env!("CARGO_MANIFEST_DIR")
    )
}

/// A reader whose "model" tells the script what to do.
fn reader(behaviour: &str) -> ClaudeReader {
    ClaudeReader::new(behaviour, script())
}

#[test]
fn reads_the_result_text_and_sends_the_exact_command_and_stdin_shape() {
    // The script exits 3 with a message if the arguments or the stdin line
    // differ from the specified shape, which would surface as an error here.
    let text = reader("ok")
        .read(IMAGE, "image/jpeg")
        .unwrap_or_else(|e| panic!("{e}"));
    assert_eq!(text, "Complete Template B-1\nsecond line");
}

#[test]
fn names_itself_after_its_spec() {
    assert_eq!(reader("haiku").name(), "claude:haiku");
}

#[test]
fn skips_blank_lines_non_json_lines_and_other_messages() {
    let text = reader("noisy").read(IMAGE, "image/jpeg").unwrap();
    assert_eq!(text, "Complete Template B-1\nsecond line");
}

#[test]
fn an_error_result_is_an_error_carrying_its_message() {
    match reader("error").read(IMAGE, "image/jpeg") {
        Err(ReadError::Protocol(message)) => assert!(message.contains("model overloaded")),
        other => panic!("expected a protocol error, got {other:?}"),
    }
}

#[test]
fn a_stream_that_ends_without_a_result_is_an_error() {
    assert!(matches!(
        reader("nores").read(IMAGE, "image/jpeg"),
        Err(ReadError::Protocol(_))
    ));
}

#[test]
fn a_command_that_cannot_start_is_a_spawn_error() {
    let missing = ClaudeReader::new("ok", "/nonexistent/claude-for-scand-tests");
    assert!(matches!(
        missing.read(IMAGE, "image/jpeg"),
        Err(ReadError::Spawn(_))
    ));
}

#[test]
fn a_child_that_outlasts_the_timeout_is_killed_and_reported() {
    let started = Instant::now();
    let slow = reader("slow").with_timeout(Duration::from_millis(400));
    let result = slow.read(IMAGE, "image/jpeg");
    assert!(
        matches!(result, Err(ReadError::Timeout(_))),
        "expected a timeout, got {result:?}"
    );
    // The script sleeps for 30 s; returning promptly shows the wait was cut.
    assert!(started.elapsed() < Duration::from_secs(10));
}
