use std::ffi::OsString;
use std::time::{Duration, Instant};

use super::{
    Backend, Deadline, HintWait, OVISOCR2_PROMPT, PageHint, ReadError, Scope, SpecError,
    SpecOptions, distinct, from_spec, from_spec_with, media_type, parse_spec, program_from_env,
    prompt_for,
};
use crate::vision;

/// A Vision page of `lines`, each a list of words (boxes do not matter here).
fn vision_page(lines: &[&[&str]]) -> vision::Page {
    let bounds = vision::Rect {
        x: 0.0,
        y: 0.0,
        width: 10.0,
        height: 10.0,
    };
    let corners = [vision::Point { x: 0.0, y: 0.0 }; 4];
    let lines = lines
        .iter()
        .map(|words| vision::Line {
            text: words.join(" "),
            candidates: vec![words.join(" ")],
            bounds,
            corners,
            words: words
                .iter()
                .map(|w| vision::Word {
                    text: (*w).to_owned(),
                    bounds,
                    corners,
                })
                .collect(),
        })
        .collect();
    vision::Page {
        width: 10,
        height: 10,
        lines,
    }
}

#[test]
fn a_vision_hint_is_its_lines_cut_to_the_bound() {
    let page = vision_page(&[&["Invoice", "42"], &[], &["Total", "due"]]);
    assert_eq!(PageHint::vision_text(&page), "Invoice 42\nTotal due");
    // Far past the bound: built no further, cut at a character boundary, and
    // the same text as the whole page's cut to the bound.
    let word = "\u{e9}t\u{e9}";
    let line: Vec<&str> = vec![word; 400];
    let lines: Vec<&[&str]> = vec![line.as_slice(); 400];
    let page = vision_page(&lines);
    let hint = PageHint::vision_text(&page);
    let whole = vec![line.join(" "); 400].join("\n");
    assert!(whole.len() > 50 * PageHint::MAX_BYTES / 10);
    assert!(hint.len() <= PageHint::MAX_BYTES && hint.len() > PageHint::MAX_BYTES - 4);
    assert!(whole.starts_with(&hint));
}

#[test]
fn a_hint_cell_is_set_once_cut_and_spent_by_its_request() {
    let cell = PageHint::new();
    assert_eq!(format!("{cell:?}"), "PageHint(not set)");
    cell.set("\u{e9}".repeat(PageHint::MAX_BYTES));
    assert_eq!(
        cell.len(),
        PageHint::MAX_BYTES,
        "cut at a character boundary"
    );
    cell.set("second".to_owned());
    assert_eq!(cell.len(), PageHint::MAX_BYTES, "the first set wins");
    assert_eq!(
        format!("{cell:?}"),
        format!("PageHint({} bytes)", PageHint::MAX_BYTES)
    );
    let text = cell.take().expect("the text");
    assert_eq!(text.len(), PageHint::MAX_BYTES);
    assert!(cell.is_empty() && cell.take().is_none());
    assert_eq!(format!("{cell:?}"), "PageHint(spent)");
    // Taken before it was set (the wait for it ran out): a later set keeps
    // nothing.
    let early = PageHint::new();
    assert!(early.take().is_none());
    early.set("late text".to_owned());
    assert!(early.is_empty() && early.take().is_none());
    // Never the text in the Debug form.
    let secret = PageHint::new();
    secret.set("salary 4711".to_owned());
    assert!(!format!("{secret:?}").contains("salary"));
    let same = PageHint::new();
    same.set("salary 4711".to_owned());
    assert_eq!(secret, same);
    assert_ne!(secret, early);
    // Closed: no hint will come; a later set keeps nothing, and a cell
    // already set keeps its text.
    let closed = PageHint::new();
    assert!(!closed.is_settled());
    assert!(closed.close(), "closed by this call");
    assert!(closed.is_settled());
    assert_eq!(format!("{closed:?}"), "PageHint(none coming)");
    assert!(!closed.close(), "closed already");
    closed.set("late text".to_owned());
    assert!(closed.take().is_none());
    assert!(!secret.close(), "a cell set keeps its text");
    let kept = secret.take();
    assert!(
        kept.as_deref() == Some("salary 4711"),
        "the text set is the text taken"
    );
    assert!(!early.close(), "a spent cell is not closed");
}

/// The fail-safe of the waits for evidence below: long enough never to end
/// a healthy run, short enough to end a broken one.
const FAIL_SAFE: Duration = Duration::from_secs(30);

/// Whether a wait on `cell` begins ([`PageHint::waiters`]) within
/// [`FAIL_SAFE`].
fn waited_on(cell: &PageHint) -> bool {
    let until = Instant::now() + FAIL_SAFE;
    while cell.waiters() == 0 {
        if Instant::now() >= until {
            return false;
        }
        std::thread::sleep(Duration::from_millis(1));
    }
    true
}

/// A wait (up to `patience`) on a cell that another thread settles with
/// `settle` once the wait is known to have begun. Returns how the wait
/// ended, whether the other thread saw the wait begin, how long the wait
/// took counted from before the other thread was spawned, and the cell.
fn wait_for_cell(
    settle: fn(&PageHint),
    patience: Duration,
) -> (HintWait, bool, Duration, std::sync::Arc<PageHint>) {
    let cell = std::sync::Arc::new(PageHint::new());
    let other = std::sync::Arc::clone(&cell);
    let started = Instant::now();
    let settler = std::thread::spawn(move || {
        let seen = waited_on(&other);
        settle(&other);
        seen
    });
    let ended = cell.wait(started + patience, None);
    let took = started.elapsed();
    let seen = settler.join().unwrap();
    (ended, seen, took, cell)
}

#[test]
fn a_wait_for_a_hint_ends_when_the_cell_settles() {
    // Filled while the wait runs: it ends then, with the text there.
    let (ended, seen, took, cell) = wait_for_cell(|c| c.set("Total due".to_owned()), FAIL_SAFE * 2);
    assert!(seen, "the wait began");
    assert_eq!(ended, HintWait::Settled);
    assert!(took < FAIL_SAFE, "{took:?}");
    assert_eq!(cell.waiters(), 0);
    let text = cell.take();
    assert!(
        text.as_deref() == Some("Total due"),
        "the text set is taken"
    );
    // Closed while the wait runs (Vision did not read the page): it ends
    // then, with no text.
    let (ended, seen, took, cell) = wait_for_cell(
        |c| {
            assert!(c.close());
        },
        FAIL_SAFE * 2,
    );
    assert!(seen, "the wait began");
    assert_eq!(ended, HintWait::Settled);
    assert!(took < FAIL_SAFE, "{took:?}");
    assert!(cell.take().is_none());
    // A cell settled already: no wait at all.
    let cell = PageHint::new();
    assert!(cell.close());
    let started = Instant::now();
    assert_eq!(cell.wait(started + FAIL_SAFE, None), HintWait::Settled);
    assert!(started.elapsed() < FAIL_SAFE);
    assert_eq!(cell.waiters(), 0);
}

#[test]
fn a_wait_for_a_hint_ends_at_its_deadline_with_the_cell_still_waiting() {
    // Nothing settles the cell: the wait ends at its deadline, not before.
    let cell = PageHint::new();
    let patience = Duration::from_millis(200);
    let started = Instant::now();
    let ended = cell.wait(started + patience, None);
    let took = started.elapsed();
    assert_eq!(ended, HintWait::TimedOut);
    assert!(took >= patience, "{took:?}");
    assert!(took < FAIL_SAFE, "{took:?}");
    assert!(!cell.is_settled());
    assert_eq!(cell.waiters(), 0);
    // A deadline passed already: no wait at all.
    let started = Instant::now();
    assert_eq!(cell.wait(started, None), HintWait::TimedOut);
}

#[test]
fn a_stop_ends_the_wait_for_a_hint() {
    let stop = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
    let cell = std::sync::Arc::new(PageHint::new());
    let started = Instant::now();
    let raiser = {
        let (stop, cell) = (std::sync::Arc::clone(&stop), std::sync::Arc::clone(&cell));
        std::thread::spawn(move || {
            let seen = waited_on(&cell);
            stop.store(true, std::sync::atomic::Ordering::SeqCst);
            seen
        })
    };
    let ended = cell.wait(started + FAIL_SAFE * 2, Some(&stop));
    let took = started.elapsed();
    assert!(raiser.join().unwrap(), "the wait began");
    assert_eq!(ended, HintWait::Stopped);
    assert!(took < FAIL_SAFE, "{took:?}");
    assert!(!cell.is_settled());
}

#[test]
fn a_wait_for_a_hint_looks_at_the_cell_then_the_stop_then_the_deadline() {
    let stop = std::sync::atomic::AtomicBool::new(true);
    let past = Instant::now();
    // Settled, with the stop set and the deadline passed: settled.
    let settled = PageHint::new();
    settled.set("Total due".to_owned());
    assert_eq!(settled.wait(past, Some(&stop)), HintWait::Settled);
    // Waiting, with the stop set and the deadline passed: stopped.
    let waiting = PageHint::new();
    assert_eq!(waiting.wait(past, Some(&stop)), HintWait::Stopped);
    assert!(!waiting.is_settled());
}

#[test]
fn a_deadline_counts_the_time_since_it_started_and_then_refuses() {
    let deadline = Deadline::start(Duration::from_secs(30));
    let left = deadline.remaining().expect("time left at once");
    assert!(left <= Duration::from_secs(30) && left > Duration::from_secs(25));

    let short = Deadline::start(Duration::from_millis(40));
    std::thread::sleep(Duration::from_millis(60));
    assert_eq!(
        short.remaining(),
        Err(ReadError::Timeout(Duration::from_millis(40)))
    );
    assert_eq!(
        Deadline::start(Duration::ZERO).remaining(),
        Err(ReadError::Timeout(Duration::ZERO))
    );
}

#[test]
fn the_time_passed_on_is_only_what_the_body_building_left() {
    let deadline = Deadline::start(Duration::from_millis(400));
    std::thread::sleep(Duration::from_millis(150));
    let left = deadline.remaining().expect("time left");
    assert!(left < Duration::from_millis(300), "{left:?}");
    assert!(left > Duration::ZERO);
}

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
    assert_eq!(
        scope("openai:http://127.0.0.1:1/v1#org/paddleocr-vl"),
        Scope::Block
    );
    assert_eq!(scope("lmstudio:ovisocr2-mlx"), Scope::Page);
    assert_eq!(scope("claude:haiku"), Scope::Page);
    assert_eq!(
        scope("openai:http://127.0.0.1:1/v1#qwen2.5-vl"),
        Scope::Page
    );
    assert_eq!(Scope::default_for_model("paddleocr-vl"), Scope::Block);
    assert_eq!(Scope::default_for_model("ovisocr2"), Scope::Page);
}

#[test]
fn a_scope_prefix_overrides_the_default_and_leaves_the_label_alone() {
    assert_eq!(scope("block=claude:haiku"), Scope::Block);
    assert_eq!(scope("block=lmstudio:ovisocr2-mlx"), Scope::Block);
    assert_eq!(scope("page=lmstudio:paddleocr-vl-1.8"), Scope::Page);
    assert_eq!(scope("page=claude:haiku"), Scope::Page);
    assert_eq!(scope("block=openai:http://127.0.0.1:1/v1#m"), Scope::Block);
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
        name("openai:http://127.0.0.1:8080/v1#my-model"),
        "openai:http://127.0.0.1:8080/v1#my-model"
    );
    // A host that is not this machine, once allowed.
    let remote = SpecOptions {
        allow_remote: true,
        ..SpecOptions::default()
    };
    assert_eq!(
        from_spec_with("openai:http://10.0.0.5:8080/v1#my-model", &remote)
            .unwrap()
            .name(),
        "openai:http://10.0.0.5:8080/v1#my-model"
    );
}

#[test]
fn an_openai_spec_is_split_at_the_first_hash_so_the_model_may_hold_more() {
    let parsed = parse_spec(
        "openai:http://127.0.0.1:1234/v1#org/model#2",
        &SpecOptions::default(),
    )
    .unwrap();
    let Backend::OpenAi {
        endpoint, model, ..
    } = parsed.backend
    else {
        panic!("an OpenAI backend");
    };
    assert_eq!(model, "org/model#2");
    assert_eq!(
        (endpoint.host.as_str(), endpoint.port, endpoint.segments),
        ("127.0.0.1", Some(1234), vec!["v1".to_owned()])
    );
}

fn parsed(spec: &str) -> super::ReaderSpec {
    parse_spec(spec, &SpecOptions::default()).unwrap_or_else(|e| panic!("{spec}: {e}"))
}

#[test]
fn a19_specs_are_checked_by_their_parsed_fields() {
    let claude = parsed("block=claude:haiku");
    assert_eq!(
        claude.backend,
        Backend::Claude {
            model: "haiku".to_owned()
        }
    );
    assert_eq!(claude.scope, Scope::Block);

    let lm = parsed("lmstudio:paddleocr-vl-1.8");
    let Backend::OpenAi {
        endpoint,
        model,
        written_as,
    } = lm.backend
    else {
        panic!("an OpenAI backend");
    };
    assert_eq!(
        (
            endpoint.host.as_str(),
            endpoint.port,
            endpoint.segments.as_slice()
        ),
        ("127.0.0.1", Some(1234), ["v1".to_owned()].as_slice())
    );
    assert_eq!(model, "paddleocr-vl-1.8");
    assert_eq!(written_as, super::Written::LmStudio);
    assert_eq!(lm.scope, Scope::Block);

    let timeout = SpecOptions {
        timeout: std::time::Duration::from_secs(300),
        ..SpecOptions::default()
    };
    let spec = parse_spec("openai:http://localhost:8080/api/v1#some/model", &timeout).unwrap();
    assert_eq!(spec.timeout, std::time::Duration::from_secs(300));
    let Backend::OpenAi {
        endpoint, model, ..
    } = spec.backend
    else {
        panic!("an OpenAI backend");
    };
    assert_eq!(endpoint.host, "localhost");
    assert_eq!(endpoint.port, Some(8080));
    assert_eq!(endpoint.segments, ["api", "v1"]);
    assert_eq!(model, "some/model");
}

#[test]
fn identities_ignore_scope_and_spelling_but_not_the_server_or_model() {
    let id = |s: &str| parsed(s).identity();
    assert_eq!(id("lmstudio:m"), id("openai:http://127.0.0.1:1234/v1#m"));
    assert_eq!(
        id("lmstudio:m"),
        id("page=openai:http://LOCALHOST:1234/v1/#m")
    );
    assert_eq!(id("claude:m"), id("block=claude:m"));
    assert_ne!(id("claude:m"), id("lmstudio:m"));
    assert_ne!(id("lmstudio:m"), id("lmstudio:n"));
    let remote = SpecOptions {
        allow_remote: true,
        ..SpecOptions::default()
    };
    let other = parse_spec("openai:http://10.0.0.5:1234/v1#m", &remote).unwrap();
    assert_ne!(id("lmstudio:m"), other.identity());
}

#[test]
fn distinct_names_the_repeated_pair() {
    let specs = [
        parsed("lmstudio:a"),
        parsed("claude:a"),
        parsed("openai:http://localhost:1234/v1#a"),
    ];
    match distinct(&specs) {
        Err(SpecError::Duplicate(first, second)) => {
            assert_eq!(first, "lmstudio:a");
            assert_eq!(second, "openai:http://localhost:1234/v1#a");
        }
        other => panic!("expected a duplicate, got {other:?}"),
    }
    assert!(distinct(&specs[..2]).is_ok());
    assert!(distinct(&[]).is_ok());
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
