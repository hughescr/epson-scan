//! The OpenAI-compatible reader against an in-process `TcpListener` stub that
//! records the request and returns a canned HTTP response. No network.

use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use scand::reader::openai::OpenAiReader;
use scand::reader::{INSTRUCTION, ReadError, Reader};
use serde_json::{Value, json};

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

fn completion(content: &str) -> String {
    json!({"choices": [{"index": 0, "message": {"role": "assistant", "content": content}}]})
        .to_string()
}

#[test]
fn posts_the_documented_request_and_returns_the_message_text() {
    let (base, stub) = serve("200 OK", Some(completion("Template B-1\nsecond line")));
    let reader = OpenAiReader::new(base, "some-model");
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
    OpenAiReader::new(base, "PaddleOCR-VL-1.8")
        .read(IMAGE, "image/jpeg")
        .unwrap();
    let body: Value = serde_json::from_slice(&stub.join().unwrap().body).unwrap();
    assert_eq!(body["messages"][0]["content"][1]["text"], "OCR:");
}

#[test]
fn an_ovisocr_model_gets_its_documented_prompt() {
    let (base, stub) = serve("200 OK", Some(completion("text")));
    OpenAiReader::new(base, "ovisocr2-mlx")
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
    OpenAiReader::new(base, "m")
        .read(IMAGE, "image/png")
        .unwrap();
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
    let result = OpenAiReader::new(base, "m").read(IMAGE, "image/jpeg");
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
    let result = OpenAiReader::new(base, "m").read(IMAGE, "image/jpeg");
    stub.join().unwrap();
    assert!(matches!(result, Err(ReadError::Malformed(_))), "{result:?}");
}

#[test]
fn json_without_a_message_is_a_malformed_error() {
    for body in [r#"{"choices":[]}"#, r#"{"foo":1}"#, r#"{"choices":[{}]}"#] {
        let (base, stub) = serve("200 OK", Some(body.to_owned()));
        let result = OpenAiReader::new(base, "m").read(IMAGE, "image/jpeg");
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
    let reader = OpenAiReader::new(base, "m").with_timeout(Duration::from_millis(400));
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
    let reader = OpenAiReader::new(format!("http://127.0.0.1:{port}/v1"), "m");
    assert!(matches!(
        reader.read(IMAGE, "image/jpeg"),
        Err(ReadError::Transport(_))
    ));
}

#[test]
fn names_itself_after_its_spec() {
    let reader = OpenAiReader::new("http://127.0.0.1:1234/v1", "paddleocr-vl-1.8");
    assert_eq!(
        reader.name(),
        "openai:http://127.0.0.1:1234/v1#paddleocr-vl-1.8"
    );
}
