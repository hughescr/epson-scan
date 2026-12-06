use std::ffi::OsString;

use super::{
    OVISOCR2_PROMPT, Scope, SpecError, from_spec, media_type, program_from_env, prompt_for,
};

/// The `OvisOCR2` prompt as documented, copied independently of the constant
/// so that an accidental edit of the constant fails a test. Source: the
/// inference example on <https://huggingface.co/ATH-MaaS/OvisOCR2> (without
/// the example's leading newline, which only separates it from the image
/// placeholder in a raw prompt string).
const OVISOCR2_DOCUMENTED: &str = r#"Extract all readable content from the image in natural human reading order and output the result as a single Markdown document. For charts or images, represent them using an HTML image tag: <img src="images/bbox_{left}_{top}_{right}_{bottom}.jpg" />, where left, top, right, bottom are bounding box coordinates scaled to [0, 1000). Format formulas as LaTeX. Format tables as HTML: <table>...</table>. Transcribe all other text as standard Markdown. Preserve the original text without translation or paraphrasing."#;

fn scope(spec: &str) -> Scope {
    from_spec(spec)
        .unwrap_or_else(|e| panic!("{spec}: {e}"))
        .scope()
}

#[test]
fn a_paddleocr_model_reads_blocks_and_every_other_model_reads_pages_by_default() {
    assert_eq!(scope("lmstudio:paddleocr-vl-1.8"), Scope::Block);
    assert_eq!(scope("lmstudio:PaddleOCR-VL"), Scope::Block);
    assert_eq!(scope("openai:http://h:1/v1#org/paddleocr-vl"), Scope::Block);
    assert_eq!(scope("lmstudio:ovisocr2-mlx"), Scope::Page);
    assert_eq!(scope("claude:haiku"), Scope::Page);
    assert_eq!(scope("openai:http://h:1/v1#qwen2.5-vl"), Scope::Page);
    assert_eq!(Scope::default_for_model("paddleocr-vl"), Scope::Block);
    assert_eq!(Scope::default_for_model("ovisocr2"), Scope::Page);
}

#[test]
fn a_scope_prefix_overrides_the_default_and_leaves_the_label_alone() {
    assert_eq!(scope("block=claude:haiku"), Scope::Block);
    assert_eq!(scope("block=lmstudio:ovisocr2-mlx"), Scope::Block);
    assert_eq!(scope("page=lmstudio:paddleocr-vl-1.8"), Scope::Page);
    assert_eq!(scope("page=claude:haiku"), Scope::Page);
    assert_eq!(scope("block=openai:http://h:1/v1#m"), Scope::Block);
    assert_eq!(name("block=claude:haiku"), "claude:haiku");
    assert_eq!(
        name("page=lmstudio:paddleocr-vl-1.8"),
        "lmstudio:paddleocr-vl-1.8"
    );
}

#[test]
fn a_bad_scope_prefix_is_rejected() {
    for spec in [
        "block=",
        "page=",
        "block=nonsense",
        "line=claude:haiku",
        "block=block=claude:haiku",
        "block=claude:",
        "=claude:haiku",
    ] {
        assert!(from_spec(spec).is_err(), "{spec:?} should be rejected");
    }
}

#[test]
fn scopes_have_names() {
    assert_eq!(Scope::Page.to_string(), "page");
    assert_eq!(Scope::Block.to_string(), "block");
}

#[test]
fn ovisocr2_gets_its_documented_prompt_verbatim() {
    assert_eq!(OVISOCR2_PROMPT, OVISOCR2_DOCUMENTED);
    assert_eq!(prompt_for("ovisocr2-mlx"), OVISOCR2_DOCUMENTED);
    assert_eq!(prompt_for("ATH-MaaS/OvisOCR2"), OVISOCR2_DOCUMENTED);
    assert_eq!(prompt_for("tokimoa/ovisocr2-mlx-8bit"), OVISOCR2_DOCUMENTED);
    assert!(
        OVISOCR2_PROMPT.starts_with(
            "Extract all readable content from the image in natural human reading order"
        )
    );
    for needle in [
        "Markdown",
        "<table>...</table>",
        "LaTeX",
        r#"<img src="images/bbox_{left}_{top}_{right}_{bottom}.jpg" />"#,
    ] {
        assert!(OVISOCR2_PROMPT.contains(needle), "{needle}");
    }
}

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
