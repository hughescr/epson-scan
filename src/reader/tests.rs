use std::ffi::OsString;

use super::{SpecError, from_spec, media_type, program_from_env, prompt_for};

fn name(spec: &str) -> String {
    from_spec(spec)
        .unwrap_or_else(|e| panic!("{spec}: {e}"))
        .name()
        .to_owned()
}

#[test]
fn specs_name_their_readers() {
    assert_eq!(name("claude:haiku"), "claude:haiku");
    assert_eq!(
        name("lmstudio:paddleocr-vl-1.8"),
        "lmstudio:paddleocr-vl-1.8"
    );
    assert_eq!(
        name("openai:http://10.0.0.5:8080/v1#my-model"),
        "openai:http://10.0.0.5:8080/v1#my-model"
    );
}

#[test]
fn an_openai_model_is_everything_after_the_last_hash() {
    assert_eq!(
        name("openai:http://h/v1#org/model#2"),
        "openai:http://h/v1#org/model#2"
    );
}

#[test]
fn bad_specs_are_rejected_with_a_reason() {
    for spec in [
        "",
        "haiku",
        "gpt:thing",
        "claude:",
        "lmstudio:",
        "openai:",
        "openai:http://host/v1",
        "openai:#model",
        "openai:http://host/v1#",
    ] {
        assert!(from_spec(spec).is_err(), "{spec:?} should be rejected");
    }
}

#[test]
fn only_plain_http_is_accepted_for_openai() {
    for spec in [
        "openai:https://host/v1#m",
        "openai:ftp://host/v1#m",
        "openai:host/v1#m",
    ] {
        assert!(
            matches!(from_spec(spec), Err(SpecError::NotHttp(_))),
            "{spec}"
        );
    }
}

#[test]
fn the_claude_program_comes_from_the_environment_value_or_defaults() {
    assert_eq!(program_from_env(None), OsString::from("claude"));
    assert_eq!(
        program_from_env(Some(OsString::new())),
        OsString::from("claude")
    );
    assert_eq!(
        program_from_env(Some(OsString::from("/opt/fake-claude"))),
        OsString::from("/opt/fake-claude")
    );
}

#[test]
fn the_prompt_depends_on_the_model() {
    assert_eq!(prompt_for("paddleocr-vl-1.8"), "OCR:");
    assert_eq!(prompt_for("PaddleOCR-VL"), "OCR:");
    assert_eq!(prompt_for("qwen2.5-vl"), super::INSTRUCTION);
}

#[test]
fn the_instruction_asks_for_a_blind_exact_transcription() {
    let text = super::INSTRUCTION.to_lowercase();
    for needle in [
        "exactly as printed",
        "one output line per printed line",
        "reading order",
        "correct nothing",
        "only the transcription",
    ] {
        assert!(text.contains(needle), "instruction lacks {needle:?}");
    }
}

#[test]
fn media_types_come_from_the_magic_bytes() {
    assert_eq!(media_type(b"\xff\xd8\xff\xe0 jpeg"), "image/jpeg");
    assert_eq!(media_type(b"\x89PNG\r\n\x1a\n rest"), "image/png");
    assert_eq!(media_type(b""), "image/jpeg");
    assert_eq!(media_type(b"unknown"), "image/jpeg");
}
