//! The OpenAI-compatible reader against an in-process `TcpListener` stub that
//! records the request and returns a canned HTTP response. No network.

use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use scand::reader::openai::OpenAiReader as Real;
use scand::reader::{INSTRUCTION, ReadError, Reader};
use serde_json::{Value, json};

/// An `OpenAiReader` for the stub's base URL, which the tests have as text.
fn reader_at(base: impl AsRef<str>, model: &str) -> Real {
    Real::new(base.as_ref().parse().expect("a base URL"), model)
}

/// Five bytes that start like a JPEG; their base64 is `/9hhYmM=`.
const IMAGE: &[u8] = b"\xff\xd8abc";

/// What the stub saw.
struct Request {
    start_line: String,
    headers: String,
    body: Vec<u8>,
}

/// Read one HTTP request (headers, then `Content-Length` body bytes).
fn read_request(stream: &mut TcpStream) -> Request {
    let mut data = Vec::new();
    let mut chunk = [0u8; 4096];
    let header_end = loop {
        if let Some(at) = data.windows(4).position(|w| w == b"\r\n\r\n") {
            break at + 4;
        }
        let n = stream.read(&mut chunk).expect("read request");
        assert!(n > 0, "connection closed before the headers ended");
        data.extend_from_slice(&chunk[..n]);
    };
    let head = String::from_utf8_lossy(&data[..header_end]).into_owned();
    let length: usize = head
        .lines()
        .find_map(|l| {
            let (name, value) = l.split_once(':')?;
            name.eq_ignore_ascii_case("content-length")
                .then(|| value.trim().parse().expect("content-length"))
        })
        .expect("a Content-Length header");
    while data.len() < header_end + length {
        let n = stream.read(&mut chunk).expect("read body");
        assert!(n > 0, "connection closed inside the body");
        data.extend_from_slice(&chunk[..n]);
    }
    Request {
        start_line: head.lines().next().unwrap_or_default().to_owned(),
        headers: head,
        body: data[header_end..header_end + length].to_vec(),
    }
}

/// Serve one connection: record the request, then send `status` and `body`.
/// With `body` of `None` the stub never answers (it holds the connection).
fn serve(status: &str, body: Option<String>) -> (String, JoinHandle<Request>) {
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind");
    let base = format!("http://{}/v1", listener.local_addr().unwrap());
    let status = status.to_owned();
    let handle = thread::spawn(move || {
        let (mut stream, _) = listener.accept().expect("accept");
        let request = read_request(&mut stream);
        match body {
            Some(body) => {
                let response = format!(
                    "HTTP/1.1 {status}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                    body.len()
                );
                stream.write_all(response.as_bytes()).expect("respond");
            }
            None => thread::sleep(Duration::from_secs(2)),
        }
        request
    });
    (base, handle)
}

/// Like [`serve`], with raw body bytes and extra header lines (each ending
/// in `\r\n`).
fn serve_raw(status: &str, extra_headers: &str, body: Vec<u8>) -> (String, JoinHandle<Request>) {
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind");
    let base = format!("http://{}/v1", listener.local_addr().unwrap());
    let head = format!(
        "HTTP/1.1 {status}\r\n{extra_headers}Content-Length: {}\r\nConnection: close\r\n\r\n",
        body.len()
    );
    let handle = thread::spawn(move || {
        let (mut stream, _) = listener.accept().expect("accept");
        let request = read_request(&mut stream);
        // The client may stop reading a body it has no use for.
        let _ = stream.write_all(head.as_bytes());
        let _ = stream.write_all(&body);
        request
    });
    (base, handle)
}

/// A completion with a `finish_reason` (`None` leaves the key out).
fn completion_finishing(content: &Value, finish: Option<Value>) -> String {
    let mut choice = json!({"index": 0, "message": {"role": "assistant", "content": content}});
    if let Some(finish) = finish {
        choice["finish_reason"] = finish;
    }
    json!({ "choices": [choice] }).to_string()
}

fn completion(content: &str) -> String {
    json!({"choices": [{"index": 0, "message": {"role": "assistant", "content": content}}]})
        .to_string()
}

#[test]
fn posts_the_documented_request_and_returns_the_message_text() {
    let (base, stub) = serve("200 OK", Some(completion("Template B-1\nsecond line")));
    let reader = reader_at(base, "some-model");
    let text = reader.read(IMAGE, "image/jpeg").unwrap();
    assert_eq!(text, "Template B-1\nsecond line");

    let request = stub.join().unwrap();
    assert_eq!(request.start_line, "POST /v1/chat/completions HTTP/1.1");
    assert!(
        request
            .headers
            .to_ascii_lowercase()
            .contains("content-type: application/json"),
        "{}",
        request.headers
    );
    let body: Value = serde_json::from_slice(&request.body).expect("JSON body");
    assert_eq!(body["model"], "some-model");
    assert_eq!(body["temperature"], json!(0));
    let messages = body["messages"].as_array().expect("messages");
    assert_eq!(messages.len(), 1);
    assert_eq!(messages[0]["role"], "user");
    let parts = messages[0]["content"].as_array().expect("content parts");
    assert_eq!(parts.len(), 2);
    assert_eq!(parts[0]["type"], "image_url");
    assert_eq!(
        parts[0]["image_url"]["url"],
        "data:image/jpeg;base64,/9hhYmM="
    );
    assert_eq!(parts[1]["type"], "text");
    assert_eq!(parts[1]["text"], INSTRUCTION);
}

#[test]
fn a_paddleocr_model_gets_the_bare_ocr_prompt() {
    let (base, stub) = serve("200 OK", Some(completion("text")));
    reader_at(base, "PaddleOCR-VL-1.8")
        .read(IMAGE, "image/jpeg")
        .unwrap();
    let body: Value = serde_json::from_slice(&stub.join().unwrap().body).unwrap();
    assert_eq!(body["messages"][0]["content"][1]["text"], "OCR:");
}

#[test]
fn an_ovisocr_model_gets_its_documented_prompt() {
    let (base, stub) = serve("200 OK", Some(completion("text")));
    reader_at(base, "ovisocr2-mlx")
        .read(IMAGE, "image/jpeg")
        .unwrap();
    let body: Value = serde_json::from_slice(&stub.join().unwrap().body).unwrap();
    let text = body["messages"][0]["content"][1]["text"].as_str().unwrap();
    assert_eq!(text, scand::reader::OVISOCR2_PROMPT);
    assert!(
        text.starts_with("Extract all readable content from the image"),
        "{text}"
    );
}

#[test]
fn the_media_type_of_the_image_goes_into_the_data_url() {
    let (base, stub) = serve("200 OK", Some(completion("text")));
    reader_at(base, "m").read(IMAGE, "image/png").unwrap();
    let body: Value = serde_json::from_slice(&stub.join().unwrap().body).unwrap();
    assert_eq!(
        body["messages"][0]["content"][0]["image_url"]["url"],
        "data:image/png;base64,/9hhYmM="
    );
}

#[test]
fn a_non_200_status_is_an_http_error_with_the_status_and_body() {
    let (base, stub) = serve(
        "500 Internal Server Error",
        Some(r#"{"error":"model crashed"}"#.to_owned()),
    );
    let result = reader_at(base, "m").read(IMAGE, "image/jpeg");
    stub.join().unwrap();
    match result {
        Err(ReadError::Http { status, body }) => {
            assert_eq!(status, 500);
            assert!(body.contains("model crashed"), "{body}");
        }
        other => panic!("expected an HTTP error, got {other:?}"),
    }
}

#[test]
fn a_body_that_is_not_json_is_a_malformed_error() {
    let (base, stub) = serve("200 OK", Some("this is not json".to_owned()));
    let result = reader_at(base, "m").read(IMAGE, "image/jpeg");
    stub.join().unwrap();
    assert!(matches!(result, Err(ReadError::Malformed(_))), "{result:?}");
}

#[test]
fn json_without_a_message_is_a_malformed_error() {
    for body in [r#"{"choices":[]}"#, r#"{"foo":1}"#, r#"{"choices":[{}]}"#] {
        let (base, stub) = serve("200 OK", Some(body.to_owned()));
        let result = reader_at(base, "m").read(IMAGE, "image/jpeg");
        stub.join().unwrap();
        assert!(
            matches!(result, Err(ReadError::Malformed(_))),
            "{body}: {result:?}"
        );
    }
}

#[test]
fn a_server_that_never_answers_times_out() {
    let (base, stub) = serve("200 OK", None);
    let started = Instant::now();
    let reader = reader_at(base, "m").with_timeout(Duration::from_millis(400));
    let result = reader.read(IMAGE, "image/jpeg");
    assert!(
        matches!(result, Err(ReadError::Timeout(_))),
        "expected a timeout, got {result:?}"
    );
    assert!(started.elapsed() < Duration::from_secs(10));
    let _ = stub.join();
}

#[test]
fn a_server_that_is_not_there_is_a_transport_error() {
    // Bind and drop to get a port that nothing listens on.
    let port = TcpListener::bind("127.0.0.1:0")
        .unwrap()
        .local_addr()
        .unwrap()
        .port();
    let reader = reader_at(format!("http://127.0.0.1:{port}/v1"), "m");
    assert!(matches!(
        reader.read(IMAGE, "image/jpeg"),
        Err(ReadError::Transport(_))
    ));
}

// ---- strict replies --------------------------------------------------------

fn read_reply(body: String) -> Result<String, ReadError> {
    let (base, stub) = serve("200 OK", Some(body));
    let result = reader_at(base, "m").read(IMAGE, "image/jpeg");
    stub.join().unwrap();
    result
}

#[test]
fn a09_a_reply_cut_off_by_the_length_limit_is_an_error_not_a_reading() {
    let body = completion_finishing(&json!("Template B-1 to supp"), Some(json!("length")));
    let result = read_reply(body);
    assert!(matches!(result, Err(ReadError::Truncated(_))), "{result:?}");
}

#[test]
fn a09_any_finish_reason_but_stop_or_none_is_an_error() {
    for reason in ["content_filter", "tool_calls", "function_call", "", "STOP"] {
        let body = completion_finishing(&json!("text"), Some(json!(reason)));
        let result = read_reply(body);
        assert!(
            matches!(result, Err(ReadError::Truncated(_))),
            "{reason:?}: {result:?}"
        );
    }
    for finish in [Some(json!("stop")), Some(Value::Null), None] {
        let body = completion_finishing(&json!("text"), finish.clone());
        assert_eq!(read_reply(body).unwrap(), "text", "{finish:?}");
    }
}

#[test]
fn a09_a_content_array_with_no_text_is_malformed() {
    for content in [
        json!([]),
        json!([{"type": "image_url", "image_url": {"url": "x"}}]),
        json!([{"type": "text"}]),
        json!([{"type": "text", "text": 5}]),
    ] {
        let result = read_reply(completion_finishing(&content, None));
        assert!(
            matches!(result, Err(ReadError::Malformed(_))),
            "{content}: {result:?}"
        );
    }
    let parts = json!([{"type": "text", "text": "one"}, {"type": "text", "text": "two"}]);
    assert_eq!(
        read_reply(completion_finishing(&parts, None)).unwrap(),
        "one\ntwo"
    );
}

#[test]
fn a09_an_empty_transcription_needs_a_present_empty_string() {
    assert_eq!(
        read_reply(completion_finishing(&json!(""), Some(json!("stop")))).unwrap(),
        ""
    );
    for content in [Value::Null, json!(5), json!({"text": "x"})] {
        let result = read_reply(completion_finishing(&content, None));
        assert!(
            matches!(result, Err(ReadError::Malformed(_))),
            "{content}: {result:?}"
        );
    }
    let result = read_reply(r#"{"choices":[{"message":{"role":"assistant"}}]}"#.to_owned());
    assert!(matches!(result, Err(ReadError::Malformed(_))), "{result:?}");
}

#[test]
fn a09_a_body_that_is_not_utf8_is_malformed_not_repaired() {
    let mut body = br#"{"choices":[{"message":{"content":"caf"#.to_vec();
    body.extend_from_slice(b"\xe9\xff");
    body.extend_from_slice(br#""}}]}"#);
    let (base, stub) = serve_raw("200 OK", "Content-Type: application/json\r\n", body);
    let result = reader_at(base, "m").read(IMAGE, "image/jpeg");
    stub.join().unwrap();
    assert!(matches!(result, Err(ReadError::Malformed(_))), "{result:?}");
}

#[test]
fn a09_an_error_status_is_read_first_and_only_a_bounded_excerpt_of_its_body() {
    // 12 MB of body that is not even UTF-8: the status must still be reported.
    let body = vec![0xFF_u8; 12 * 1024 * 1024];
    let (base, stub) = serve_raw("500 Internal Server Error", "", body);
    let result = reader_at(base, "m").read(IMAGE, "image/jpeg");
    let _ = stub.join();
    match result {
        Err(ReadError::Http { status, body }) => {
            assert_eq!(status, 500);
            // 500 source bytes; each bad byte decodes to one 3-byte U+FFFD.
            assert!(
                body.chars().count() <= 500,
                "the excerpt is bounded: {}",
                body.chars().count()
            );
        }
        other => panic!("expected an HTTP error, got {other:?}"),
    }
}

#[test]
fn a09_a_success_body_over_the_cap_is_an_error() {
    let mut body = br#"{"choices":[{"message":{"content":""#.to_vec();
    body.resize(body.len() + 20 * 1024 * 1024, b'a');
    body.extend_from_slice(br#""}}]}"#);
    let (base, stub) = serve_raw("200 OK", "", body);
    let result = reader_at(base, "m").read(IMAGE, "image/jpeg");
    let _ = stub.join();
    assert!(
        matches!(result, Err(ReadError::TooLarge(_))),
        "a 20 MiB reply is refused: {:?}",
        result.map(|t| t.len())
    );
}

#[test]
fn a06_a_redirect_is_not_followed() {
    let (elsewhere, other) = serve("200 OK", Some(completion("from elsewhere")));
    let (base, stub) = serve_raw(
        "302 Found",
        &format!("Location: {elsewhere}/chat/completions\r\n"),
        Vec::new(),
    );
    let result = reader_at(base, "m").read(IMAGE, "image/jpeg");
    stub.join().unwrap();
    assert!(
        matches!(result, Err(ReadError::Http { status: 302, .. })),
        "{result:?}"
    );
    // The second server never saw a connection: connect to it ourselves so its
    // thread can finish, and check it received only that.
    let address = elsewhere
        .trim_start_matches("http://")
        .trim_end_matches("/v1")
        .to_owned();
    let _ = TcpStream::connect(&address)
        .and_then(|mut s| s.write_all(b"POST /x HTTP/1.1\r\nContent-Length: 0\r\n\r\n"));
    let seen = other.join().unwrap();
    assert!(
        seen.body.is_empty(),
        "nothing was posted to the redirect target"
    );
}

/// Whether anything connected to `listener` within a short wait.
fn connected(listener: &TcpListener) -> bool {
    listener.set_nonblocking(true).expect("nonblocking");
    thread::sleep(Duration::from_millis(300));
    listener.accept().is_ok()
}

#[test]
fn a_deadline_that_has_already_passed_sends_nothing() {
    // The deadline starts before the body is built, so a call whose time is
    // gone by the time the body exists never connects.
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind");
    let base = format!("http://{}/v1", listener.local_addr().unwrap());
    let reader = reader_at(base, "m").with_timeout(Duration::ZERO);
    let result = reader.read(IMAGE, "image/jpeg");
    assert!(matches!(result, Err(ReadError::Timeout(_))), "{result:?}");
    assert!(!connected(&listener), "the single-image call connected");
}

/// A server that accepts one connection, reads the whole request and never
/// answers for `hold`.
fn silent_server(hold: Duration) -> String {
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind");
    let base = format!("http://{}/v1", listener.local_addr().unwrap());
    thread::spawn(move || {
        if let Ok((mut stream, _)) = listener.accept() {
            let _ = read_request(&mut stream);
            thread::sleep(hold);
        }
    });
    base
}

/// The deadline covers building the request: with an image large enough that
/// building the request takes a measurable time, a call against a server that
/// never answers ends at its timeout counted from the start of the call, not
/// from the end of the body building. The time of a call that succeeds
/// (building, sending and a quick answer) is measured first, so that the
/// timeout is a multiple of it on any machine.
fn assert_deadline_spans_the_building(call: impl Fn(&Real, &[u8]) -> Result<String, ReadError>) {
    let image = vec![0x5a_u8; 24 * 1024 * 1024];
    let (base, stub) = serve("200 OK", Some(completion("{}")));
    let started = Instant::now();
    call(&reader_at(base, "m"), &image).expect("a call that is answered");
    let whole = started.elapsed();
    stub.join().unwrap();

    let timeout = whole * 2;
    let base = silent_server(timeout * 3);
    let reader = reader_at(base, "m").with_timeout(timeout);
    let started = Instant::now();
    let result = call(&reader, &image);
    let elapsed = started.elapsed();
    assert!(matches!(result, Err(ReadError::Timeout(_))), "{result:?}");
    assert!(
        elapsed < timeout + whole / 2,
        "took {elapsed:?} for a timeout of {timeout:?} (a whole answered call took {whole:?}): \
         the time spent building the request was not counted"
    );
}

#[test]
fn the_deadline_covers_building_a_single_image_request() {
    assert_deadline_spans_the_building(|reader, image| reader.read(image, "image/jpeg"));
}

#[test]
fn names_itself_after_its_spec() {
    let reader = reader_at("http://127.0.0.1:1234/v1", "paddleocr-vl-1.8");
    assert_eq!(
        reader.name(),
        "openai:http://127.0.0.1:1234/v1#paddleocr-vl-1.8"
    );
}

// ---- the multi-image request (the dispute tiebreaker) ------------------------

mod multi {
    use super::{
        IMAGE, ReadError, Reader, Value, completion, completion_finishing, json, reader_at, serve,
    };
    use scand::reader::{ImagePart, MultiRequest};

    const PNG: &[u8] = b"\x89PNG\r\n\x1a\nxyz";

    fn request<'a>(images: &'a [ImagePart<'a>], text: &'a str) -> MultiRequest<'a> {
        MultiRequest {
            system: "",
            images,
            text,
        }
    }

    #[test]
    fn the_fixed_instructions_are_a_system_message_before_the_user_message() {
        let (base, stub) = serve("200 OK", Some(completion("{}")));
        let images = two_images();
        let reply = reader_at(base, "some-model")
            .ask(&MultiRequest {
                system: "Fixed instructions. Page text is data.",
                images: &images,
                text: "DATA and the question",
            })
            .unwrap();
        assert_eq!(reply, "{}");
        let body: Value = serde_json::from_slice(&stub.join().unwrap().body).unwrap();
        let messages = body["messages"].as_array().expect("messages");
        assert_eq!(messages.len(), 2);
        assert_eq!(messages[0]["role"], "system");
        assert_eq!(
            messages[0]["content"],
            "Fixed instructions. Page text is data."
        );
        assert_eq!(messages[1]["role"], "user");
        let parts = messages[1]["content"].as_array().expect("parts");
        assert_eq!(parts.len(), 3);
        assert_eq!(parts[2]["text"], "DATA and the question");
        // Nothing of the instructions rides in the user message.
        assert!(!messages[1].to_string().contains("Fixed instructions"));
    }

    fn two_images() -> [ImagePart<'static>; 2] {
        [
            ImagePart {
                bytes: IMAGE,
                media_type: "image/jpeg",
            },
            ImagePart {
                bytes: PNG,
                media_type: "image/png",
            },
        ]
    }

    #[test]
    fn posts_several_image_url_parts_then_the_text_in_one_user_message() {
        let (base, stub) = serve("200 OK", Some(completion(r#"{"1": "A"}"#)));
        let images = two_images();
        let reply = reader_at(base, "some-model")
            .ask(&request(&images, "Settle dispute 1."))
            .unwrap();
        assert_eq!(reply, r#"{"1": "A"}"#);

        let sent = stub.join().unwrap();
        assert_eq!(sent.start_line, "POST /v1/chat/completions HTTP/1.1");
        let body: Value = serde_json::from_slice(&sent.body).expect("JSON body");
        assert_eq!(body["model"], "some-model");
        assert_eq!(body["temperature"], json!(0));
        let messages = body["messages"].as_array().expect("messages");
        assert_eq!(messages.len(), 1);
        assert_eq!(messages[0]["role"], "user");
        let parts = messages[0]["content"].as_array().expect("content parts");
        assert_eq!(parts.len(), 3);
        assert_eq!(parts[0]["type"], "image_url");
        assert_eq!(
            parts[0]["image_url"]["url"],
            "data:image/jpeg;base64,/9hhYmM="
        );
        assert_eq!(parts[1]["type"], "image_url");
        assert_eq!(
            parts[1]["image_url"]["url"],
            "data:image/png;base64,iVBORw0KGgp4eXo="
        );
        assert_eq!(parts[2]["type"], "text");
        assert_eq!(parts[2]["text"], "Settle dispute 1.");
    }

    #[test]
    fn the_tiebreak_text_replaces_the_transcription_prompt_whatever_the_model() {
        let (base, stub) = serve("200 OK", Some(completion("{}")));
        let images = two_images();
        reader_at(base, "PaddleOCR-VL-1.8")
            .ask(&request(&images, "the question"))
            .unwrap();
        let body: Value = serde_json::from_slice(&stub.join().unwrap().body).unwrap();
        assert_eq!(body["messages"][0]["content"][2]["text"], "the question");
    }

    #[test]
    fn a_non_200_status_is_an_http_error() {
        let (base, stub) = serve("503 Service Unavailable", Some("busy".to_owned()));
        let images = two_images();
        let result = reader_at(base, "m").ask(&request(&images, "q"));
        assert!(
            matches!(result, Err(ReadError::Http { status: 503, .. })),
            "{result:?}"
        );
        stub.join().unwrap();
    }

    #[test]
    fn a_reply_cut_off_by_the_length_limit_is_truncated() {
        let (base, stub) = serve(
            "200 OK",
            Some(completion_finishing(
                &json!("{\"1\": "),
                Some(json!("length")),
            )),
        );
        let images = two_images();
        let result = reader_at(base, "m").ask(&request(&images, "q"));
        assert!(matches!(result, Err(ReadError::Truncated(_))), "{result:?}");
        stub.join().unwrap();
    }

    #[test]
    fn a_deadline_that_has_already_passed_sends_nothing() {
        let listener = std::net::TcpListener::bind("127.0.0.1:0").expect("bind");
        let base = format!("http://{}/v1", listener.local_addr().unwrap());
        let images = two_images();
        let reader = reader_at(base, "m").with_timeout(std::time::Duration::ZERO);
        let result = reader.ask(&request(&images, "q"));
        assert!(matches!(result, Err(ReadError::Timeout(_))), "{result:?}");
        assert!(
            !super::connected(&listener),
            "the multi-image call connected"
        );
    }

    #[test]
    fn the_deadline_covers_building_a_multi_image_request() {
        super::assert_deadline_spans_the_building(|reader, image| {
            let images = [
                ImagePart {
                    bytes: image,
                    media_type: "image/jpeg",
                },
                ImagePart {
                    bytes: PNG,
                    media_type: "image/png",
                },
            ];
            reader.ask(&request(&images, "q"))
        });
    }

    #[test]
    fn a_server_that_never_answers_times_out() {
        let (base, stub) = serve("200 OK", None);
        let images = two_images();
        let reader = reader_at(base, "m").with_timeout(std::time::Duration::from_millis(400));
        let result = reader.ask(&request(&images, "q"));
        assert!(matches!(result, Err(ReadError::Timeout(_))), "{result:?}");
        let _ = stub.join();
    }
}
