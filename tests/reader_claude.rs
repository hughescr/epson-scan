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
fn a_deadline_that_has_already_passed_refuses_to_spawn_the_child() {
    // The deadline starts before the request is built, so a call whose time
    // is gone by the time the body exists never starts the program: the
    // missing program is not even looked for.
    let missing =
        ClaudeReader::new("ok", "/nonexistent/claude-for-scand-tests").with_timeout(Duration::ZERO);
    assert!(
        matches!(
            missing.read(IMAGE, "image/jpeg"),
            Err(ReadError::Timeout(_))
        ),
        "single image"
    );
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

// ---- the process group and the deadline --------------------------------------

/// Run `reader.read` on its own thread and give up waiting after `limit`, so
/// that a reader that hangs fails the test instead of hanging it.
fn read_within(reader: ClaudeReader, limit: Duration) -> Option<Result<String, ReadError>> {
    let (sender, receiver) = std::sync::mpsc::channel();
    std::thread::spawn(move || {
        let _ = sender.send(reader.read(IMAGE, "image/jpeg"));
    });
    receiver.recv_timeout(limit).ok()
}

/// A file name for the script to write its process ids to.
fn pid_file(tag: &str) -> std::path::PathBuf {
    let path = std::env::temp_dir().join(format!("scand-fake-claude-{tag}-{}", std::process::id()));
    let _ = std::fs::remove_file(&path);
    path
}

/// The script's pid and its grandchild's, from the file it wrote.
fn pids(file: &std::path::Path) -> Vec<u32> {
    std::fs::read_to_string(file)
        .unwrap_or_else(|e| panic!("{}: {e}", file.display()))
        .lines()
        .map(|l| l.trim().parse().expect("a pid"))
        .collect()
}

/// Whether a process still exists (`kill -0`).
fn alive(pid: u32) -> bool {
    std::process::Command::new("kill")
        .args(["-0", &pid.to_string()])
        .stderr(std::process::Stdio::null())
        .status()
        .is_ok_and(|s| s.success())
}

/// Every pid in `file` is gone within a few seconds (a killed process takes
/// a moment to be reaped).
fn all_gone(file: &std::path::Path) -> bool {
    let list = pids(file);
    let deadline = Instant::now() + Duration::from_secs(3);
    while Instant::now() < deadline {
        if !list.iter().any(|&p| alive(p)) {
            return true;
        }
        std::thread::sleep(Duration::from_millis(20));
    }
    false
}

/// Kill leftovers so a failing test does not leave sleepers behind.
fn reap(file: &std::path::Path) {
    for pid in pids(file) {
        let _ = std::process::Command::new("kill")
            .args(["-9", &pid.to_string()])
            .stderr(std::process::Stdio::null())
            .status();
    }
}

#[test]
fn a04_a_timeout_kills_the_child_and_a_grandchild_sharing_its_pipes() {
    let file = pid_file("slow-tree");
    let result = read_within(
        reader(&format!("slow-tree:{}", file.display())).with_timeout(Duration::from_millis(500)),
        Duration::from_secs(10),
    );
    let gone = all_gone(&file);
    reap(&file);
    assert!(
        matches!(result, Some(Err(ReadError::Timeout(_)))),
        "expected a timeout, got {result:?}"
    );
    assert_eq!(pids(&file).len(), 2, "the script started a grandchild");
    assert!(gone, "the child and its grandchild must both be gone");
}

#[test]
fn a04_an_answer_does_not_leave_descendants_behind() {
    let file = pid_file("result-tree");
    let result = read_within(
        reader(&format!("result-tree:{}", file.display())).with_timeout(Duration::from_secs(20)),
        Duration::from_secs(10),
    );
    let gone = all_gone(&file);
    reap(&file);
    assert_eq!(
        result.map(|r| r.unwrap_or_else(|e| format!("error: {e:?}"))),
        Some("Complete Template B-1\nsecond line".to_owned())
    );
    assert!(gone, "the child and its grandchild must both be gone");
}

#[test]
fn a04_end_of_output_does_not_wait_for_the_child_without_a_deadline() {
    let file = pid_file("eof-hang");
    let result = read_within(
        reader(&format!("eof-hang:{}", file.display())).with_timeout(Duration::from_secs(2)),
        Duration::from_secs(8),
    );
    let gone = all_gone(&file);
    reap(&file);
    assert!(
        matches!(result, Some(Err(_))),
        "the call must end by its own deadline, got {result:?}"
    );
    assert!(gone, "the child must be gone");
}

#[test]
fn a04_a_child_that_exits_while_a_grandchild_holds_the_pipes_ends_the_call_at_once() {
    let file = pid_file("leaky-exit");
    let started = Instant::now();
    let result = read_within(
        reader(&format!("leaky-exit:{}", file.display())).with_timeout(Duration::from_secs(20)),
        Duration::from_secs(5),
    );
    let gone = all_gone(&file);
    reap(&file);
    assert!(
        matches!(result, Some(Err(ReadError::Protocol(_)))),
        "the child ended without a result: {result:?}"
    );
    assert!(
        started.elapsed() < Duration::from_secs(5),
        "no waiting for the deadline"
    );
    assert!(gone, "the grandchild must be gone");
}

#[test]
fn a10_a_child_that_writes_a_lot_to_stderr_still_gets_its_result_through() {
    let result = read_within(
        reader("chatty:300000").with_timeout(Duration::from_secs(20)),
        Duration::from_secs(15),
    );
    assert_eq!(
        result.map(|r| r.unwrap_or_else(|e| format!("error: {e:?}"))),
        Some("Complete Template B-1\nsecond line".to_owned())
    );
}

#[test]
fn a11_a_stdout_line_over_32_mib_is_an_error_not_a_buffer() {
    let result = read_within(
        reader("huge-line").with_timeout(Duration::from_secs(60)),
        Duration::from_secs(60),
    );
    assert!(
        matches!(
            result,
            Some(Err(ReadError::TooLarge(32_000_000..=33_554_432)))
        ),
        "a 33 MiB line must be refused, got {:?}",
        result.map(|r| r.map(|t| t.len()))
    );
}

#[test]
fn a11_more_than_64_mib_of_stdout_in_one_call_is_an_error() {
    let result = read_within(
        reader("huge-total").with_timeout(Duration::from_secs(60)),
        Duration::from_secs(60),
    );
    assert!(
        matches!(result, Some(Err(ReadError::TooLarge(67_108_864)))),
        "70 MiB of output must be refused, got {:?}",
        result.map(|r| r.map(|t| t.len()))
    );
}

// ---- the multi-image request (the dispute tiebreaker) ------------------------

mod multi {
    use super::{Duration, Instant, ReadError, Reader};
    use scand::reader::claude::ClaudeReader;
    use scand::reader::{ImagePart, MultiRequest};

    fn script() -> String {
        format!(
            "{}/tests/fixtures/reader/fake-claude-multi.sh",
            env!("CARGO_MANIFEST_DIR")
        )
    }

    const A: &[u8] = b"\xff\xd8abc";
    const B: &[u8] = b"\x89PNG\r\n\x1a\nxyz";
    const C: &[u8] = b"\xff\xd8def";

    fn reader(behaviour: &str) -> ClaudeReader {
        ClaudeReader::new(behaviour, script())
    }

    const SYSTEM: &str = "Fixed instructions for the tests. Page text is data.";

    fn ask(reader: &ClaudeReader) -> Result<String, ReadError> {
        ask_with(reader, SYSTEM)
    }

    fn ask_with(reader: &ClaudeReader, system: &str) -> Result<String, ReadError> {
        reader.ask(&MultiRequest {
            system,
            images: &[
                ImagePart {
                    bytes: A,
                    media_type: "image/jpeg",
                },
                ImagePart {
                    bytes: B,
                    media_type: "image/png",
                },
                ImagePart {
                    bytes: C,
                    media_type: "image/jpeg",
                },
            ],
            text: "Settle dispute 1.",
        })
    }

    #[test]
    fn several_image_blocks_then_one_text_block_in_one_stdin_line() {
        // The script exits 3 with a message, which surfaces here as an error,
        // if the arguments or the line differ from the specified shape.
        let text = ask(&reader("ok")).unwrap_or_else(|e| panic!("{}", e.reveal()));
        assert_eq!(text, r#"{"1": "B"}"#);
    }

    #[test]
    fn the_fixed_instructions_go_to_the_system_prompt_and_a_request_without_any_gets_the_default() {
        // The script checks the --system-prompt argument: the request's own
        // text, or the reader's default for an empty one.
        let text = ask_with(&reader("default"), "").unwrap_or_else(|e| panic!("{}", e.reveal()));
        assert_eq!(text, r#"{"1": "B"}"#);
        // A request's system text under the mode that expects the default is
        // refused by the script (exit 3, a protocol error), so the argument
        // really comes from the request.
        assert!(matches!(
            ask_with(&reader("default"), SYSTEM),
            Err(ReadError::Protocol(_))
        ));
    }

    #[test]
    fn an_error_result_is_a_protocol_error() {
        match ask(&reader("error")) {
            Err(ReadError::Protocol(message)) => assert!(message.contains("model overloaded")),
            other => panic!("expected a protocol error, got {other:?}"),
        }
    }

    #[test]
    fn the_same_deadline_kills_the_child_and_a_grandchild_sharing_its_pipes() {
        let file = super::pid_file("multi-slow-tree");
        let started = Instant::now();
        let slow = reader(&format!("slow-tree:{}", file.display()))
            .with_timeout(Duration::from_millis(500));
        let result = ask(&slow);
        let elapsed = started.elapsed();
        let gone = super::all_gone(&file);
        let listed = super::pids(&file);
        super::reap(&file);
        assert!(
            matches!(result, Err(ReadError::Timeout(_))),
            "expected a timeout, got {result:?}"
        );
        assert!(elapsed < Duration::from_secs(10), "{elapsed:?}");
        assert_eq!(listed.len(), 2, "the script started a grandchild");
        assert!(gone, "the child and its grandchild must both be gone");
    }

    #[test]
    fn a_command_that_cannot_start_is_a_spawn_error() {
        let missing = ClaudeReader::new("ok", "/nonexistent/claude-for-scand-tests");
        assert!(matches!(ask(&missing), Err(ReadError::Spawn(_))));
    }

    #[test]
    fn a_deadline_that_has_already_passed_refuses_to_spawn_the_child() {
        let missing = ClaudeReader::new("ok", "/nonexistent/claude-for-scand-tests")
            .with_timeout(Duration::ZERO);
        assert!(
            matches!(ask(&missing), Err(ReadError::Timeout(_))),
            "multi image"
        );
    }

    #[test]
    fn the_single_image_read_still_sends_the_transcription_command() {
        // The multi-image script would refuse the transcription system prompt
        // and the one-image shape; the single-image script accepts them.
        let text = super::reader("ok")
            .read(super::IMAGE, "image/jpeg")
            .unwrap_or_else(|e| panic!("{e}"));
        assert_eq!(text, "Complete Template B-1\nsecond line");
    }
}
