//! Protocol tests of the stdin/stdout server (`paddle_engine::serve`), GPU-free:
//! the generic loop runs over in-memory frames with a fake handler.

use paddle_engine::api::ReadError;
use paddle_engine::serve::{
    Exit, Fnv64, HashError, Hello, Item, ItemResult, MAX_HEADER, MAX_ITEM_BYTES, MAX_ITEMS, MAX_REQUEST_BYTES, Next, Options,
    Request, map_read_results, model_hash, parse_args, read_request, serve, watch_input, write_frame,
};
use serde_json::{Value, json};
use std::ffi::OsString;
use std::io::{Cursor, Read};
use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::mpsc;
use std::time::{Duration, Instant};

// ---------------------------------------------------------------- helpers

fn frame(header: &[u8]) -> Vec<u8> {
    let mut v = (header.len() as u32).to_be_bytes().to_vec();
    v.extend_from_slice(header);
    v
}

/// A request frame: header JSON then the payloads back to back.
fn request(header: &Value, payloads: &[&[u8]]) -> Vec<u8> {
    let mut v = frame(&serde_json::to_vec(header).unwrap());
    for p in payloads {
        v.extend_from_slice(p);
    }
    v
}

/// A well-formed read request with items `(id, bytes)`.
fn read_req(id: u64, items: &[(u64, &[u8])], options: Option<Value>) -> Vec<u8> {
    let list: Vec<Value> = items.iter().map(|(i, b)| json!({"id": i, "len": b.len()})).collect();
    let mut h = json!({"type": "read", "id": id, "items": list});
    if let Some(o) = options {
        h["options"] = o;
    }
    let payloads: Vec<&[u8]> = items.iter().map(|(_, b)| *b).collect();
    request(&h, &payloads)
}

/// Split an output stream into its JSON frames.
fn frames(mut out: &[u8]) -> Vec<Value> {
    let mut v = Vec::new();
    while !out.is_empty() {
        let n = u32::from_be_bytes(out[..4].try_into().unwrap()) as usize;
        v.push(serde_json::from_slice(&out[4..4 + n]).unwrap());
        out = &out[4 + n..];
    }
    v
}

fn hello() -> Hello {
    Hello { dir: "/model/dir".into(), hash: "fnv1a64:0123456789abcdef".into() }
}

/// One handler call: request id, item ids, options.
type Call = (u64, Vec<u64>, Options);

/// Run the loop over `input` with a handler that answers every item with
/// `text-<id>` and records each call as (request id, item ids, options).
fn run(input: Vec<u8>) -> (Exit, Vec<Value>, Vec<Call>) {
    let mut calls = Vec::new();
    let mut out = Vec::new();
    let exit = serve(
        Cursor::new(input),
        &mut out,
        &hello(),
        |_| {},
        |r: Request| {
            calls.push((r.id, r.items.iter().map(|i| i.id).collect(), r.options));
            r.items.iter().map(|i| ItemResult::Text(format!("text-{}", i.id))).collect()
        },
    );
    (exit, frames(&out), calls)
}

fn kind(f: &Value) -> &str {
    f["kind"].as_str().unwrap()
}

// ---------------------------------------------------------------- framing

#[test]
fn write_frame_layout_and_round_trip() {
    let mut buf = Vec::new();
    write_frame(&mut buf, b"{\"a\":1}").unwrap();
    assert_eq!(&buf[..4], &[0, 0, 0, 7]);
    assert_eq!(&buf[4..], b"{\"a\":1}");

    let input = read_req(17, &[(0, b"abc"), (1, b"de")], Some(json!({"pixel_scale": 0.6667})));
    let Next::Request(req) = read_request(&mut Cursor::new(input)).unwrap() else { panic!("not a request") };
    assert_eq!(req.id, 17);
    assert_eq!(req.items, vec![Item { id: 0, data: b"abc".to_vec() }, Item { id: 1, data: b"de".to_vec() }]);
    assert_eq!(req.options, Options { pixel_scale: Some(0.6667), min_pixels: None });
}

#[test]
fn eof_at_a_boundary_is_a_clean_end() {
    let (exit, out, calls) = run(Vec::new());
    assert_eq!(exit, Exit::Clean);
    assert_eq!(exit.code(), 0);
    assert!(calls.is_empty());
    assert_eq!(out.len(), 1);
    assert_eq!(out[0]["type"], "hello");

    // After a complete request too.
    let (exit, out, _) = run(read_req(1, &[(0, b"x")], None));
    assert_eq!(exit, Exit::Clean);
    assert_eq!(out.len(), 2);
}

#[test]
fn hello_frame_content() {
    let (_, out, _) = run(Vec::new());
    let h = &out[0];
    assert_eq!(h["type"], "hello");
    assert_eq!(h["protocol"], 1);
    assert_eq!(h["engine"], "paddle");
    assert_eq!(h["model"]["dir"], "/model/dir");
    assert_eq!(h["model"]["hash"], "fnv1a64:0123456789abcdef");
    assert_eq!(h["limits"]["max_items"], 256);
    assert_eq!(h["limits"]["max_item_bytes"], 67_108_864);
    assert_eq!(h["limits"]["max_request_bytes"], 1_073_741_824u64);
    // The options this server accepts besides pixel_scale: a client that
    // needs min_pixels refuses a server whose hello lacks it.
    assert_eq!(h["options"], json!(["min_pixels"]));
}

fn assert_stream_error(input: Vec<u8>, want_kind: &str) {
    let (exit, out, calls) = run(input);
    assert_eq!(exit, Exit::OutOfStep, "{want_kind}");
    assert_eq!(exit.code(), 2);
    assert!(calls.is_empty());
    assert_eq!(out.len(), 2, "hello then one error");
    assert_eq!(out[1]["type"], "error");
    assert_eq!(kind(&out[1]), want_kind);
}

#[test]
fn eof_inside_a_frame_is_framing() {
    // Inside the length.
    assert_stream_error(vec![0, 0], "framing");
    // Inside the header.
    let mut v = 50u32.to_be_bytes().to_vec();
    v.extend_from_slice(b"{\"type\":");
    assert_stream_error(v, "framing");
    // Inside the payload.
    let mut v = read_req(3, &[(0, b"abcdef")], None);
    v.truncate(v.len() - 2);
    let (exit, out, calls) = run(v);
    assert_eq!(exit, Exit::OutOfStep);
    assert!(calls.is_empty());
    assert_eq!(kind(&out[1]), "framing");
    assert_eq!(out[1]["id"], 3, "the request id is known");
}

#[test]
fn header_length_zero_and_too_big_are_framing() {
    assert_stream_error(vec![0, 0, 0, 0], "framing");
    // No body follows: the length alone is rejected, nothing is allocated or read.
    assert_stream_error(((MAX_HEADER + 1) as u32).to_be_bytes().to_vec(), "framing");
    assert_stream_error(u32::MAX.to_be_bytes().to_vec(), "framing");
    // Exactly MAX_HEADER is a legal length (here the body is missing: framing for EOF).
    assert_stream_error((MAX_HEADER as u32).to_be_bytes().to_vec(), "framing");
}

#[test]
fn header_that_is_not_a_json_object_is_framing() {
    assert_stream_error(frame(b"this is not json"), "framing");
    assert_stream_error(frame(&[0xff, 0xfe, 0x7b]), "framing");
    assert_stream_error(frame(b"[1,2,3]"), "framing");
    assert_stream_error(frame(b"\"read\""), "framing");
    assert_stream_error(frame(b"42"), "framing");
    assert_stream_error(frame(b"null"), "framing");
    assert_stream_error(frame(b"{} trailing"), "framing");
    // Deeply nested input must not overflow the stack.
    let deep = format!("{}{}", "[".repeat(100_000), "]".repeat(100_000));
    assert_stream_error(frame(deep.as_bytes()), "framing");
}

#[test]
fn items_missing_or_malformed_are_framing() {
    for header in [
        json!({"type": "read", "id": 1}),
        json!({"type": "read", "id": 1, "items": 5}),
        json!({"type": "read", "id": 1, "items": "x"}),
        json!({"type": "read", "id": 1, "items": [5]}),
        json!({"type": "read", "id": 1, "items": [{"id": 0}]}),
        json!({"type": "read", "id": 1, "items": [{"len": 3}]}),
        json!({"type": "read", "id": 1, "items": [{"id": "0", "len": 3}]}),
        json!({"type": "read", "id": 1, "items": [{"id": 0, "len": -3}]}),
        json!({"type": "read", "id": 1, "items": [{"id": 0, "len": 3.5}]}),
        json!({"type": "read", "id": 1, "items": [{"id": 0, "len": 3}, {"id": 1, "len": "3"}]}),
    ] {
        assert_stream_error(request(&header, &[b"abc"]), "framing");
    }
}

#[test]
fn too_many_items_is_too_large() {
    let list: Vec<Value> = (0..=MAX_ITEMS as u64).map(|i| json!({"id": i, "len": 1})).collect();
    let h = json!({"type": "read", "id": 9, "items": list});
    // The payload is not sent: the server must not wait for it.
    let (exit, out, calls) = run(request(&h, &[]));
    assert_eq!(exit, Exit::OutOfStep);
    assert!(calls.is_empty());
    assert_eq!(kind(&out[1]), "too-large");
    assert_eq!(out[1]["id"], 9);

    // MAX_ITEMS exactly is fine.
    let items: Vec<(u64, &[u8])> = (0..MAX_ITEMS as u64).map(|i| (i, &b"x"[..])).collect();
    let (exit, out, calls) = run(read_req(1, &items, None));
    assert_eq!(exit, Exit::Clean);
    assert_eq!(calls.len(), 1);
    assert_eq!(out[1]["items"].as_array().unwrap().len(), MAX_ITEMS);
}

#[test]
fn item_too_large_is_too_large() {
    let h = json!({"type": "read", "id": 2, "items": [{"id": 0, "len": 10}, {"id": 1, "len": MAX_ITEM_BYTES + 1}]});
    assert_stream_error(request(&h, &[]), "too-large");
    let h = json!({"type": "read", "id": 2, "items": [{"id": 0, "len": u64::MAX}]});
    assert_stream_error(request(&h, &[]), "too-large");
}

#[test]
fn payload_sum_too_large_is_too_large() {
    // 17 x 64 MiB > 1 GiB, each item alone is within its limit.
    let n = (MAX_REQUEST_BYTES / MAX_ITEM_BYTES) as usize + 1;
    let list: Vec<Value> = (0..n as u64).map(|i| json!({"id": i, "len": MAX_ITEM_BYTES})).collect();
    let h = json!({"type": "read", "id": 5, "items": list});
    assert_stream_error(request(&h, &[]), "too-large");
}

// ------------------------------------------------------------ bad requests

#[test]
fn bad_requests_are_answered_and_the_loop_continues() {
    let bad: Vec<(&str, Value)> = vec![
        ("wrong type", json!({"type": "ping", "id": 1, "items": [{"id": 0, "len": 3}]})),
        ("missing type", json!({"id": 1, "items": [{"id": 0, "len": 3}]})),
        ("missing id", json!({"type": "read", "items": [{"id": 0, "len": 3}]})),
        ("string id", json!({"type": "read", "id": "1", "items": [{"id": 0, "len": 3}]})),
        ("float id", json!({"type": "read", "id": 1.5, "items": [{"id": 0, "len": 3}]})),
        ("negative id", json!({"type": "read", "id": -1, "items": [{"id": 0, "len": 3}]})),
        ("no items", json!({"type": "read", "id": 1, "items": []})),
        ("duplicate ids", json!({"type": "read", "id": 1, "items": [{"id": 4, "len": 3}, {"id": 4, "len": 3}]})),
        ("zero len", json!({"type": "read", "id": 1, "items": [{"id": 0, "len": 3}, {"id": 1, "len": 0}]})),
        ("unknown option", json!({"type": "read", "id": 1, "items": [{"id": 0, "len": 3}], "options": {"max_pixels": 300000}})),
        ("options not an object", json!({"type": "read", "id": 1, "items": [{"id": 0, "len": 3}], "options": 3})),
        ("options null", json!({"type": "read", "id": 1, "items": [{"id": 0, "len": 3}], "options": null})),
        ("scale zero", json!({"type": "read", "id": 1, "items": [{"id": 0, "len": 3}], "options": {"pixel_scale": 0}})),
        ("scale negative", json!({"type": "read", "id": 1, "items": [{"id": 0, "len": 3}], "options": {"pixel_scale": -0.5}})),
        ("scale above one", json!({"type": "read", "id": 1, "items": [{"id": 0, "len": 3}], "options": {"pixel_scale": 1.0001}})),
        ("scale string", json!({"type": "read", "id": 1, "items": [{"id": 0, "len": 3}], "options": {"pixel_scale": "0.5"}})),
        ("scale null", json!({"type": "read", "id": 1, "items": [{"id": 0, "len": 3}], "options": {"pixel_scale": null}})),
    ];
    for (name, header) in bad {
        // The payload bytes (3 + 0..3) are fully read and discarded; the next request is answered.
        let mut input = request(&header, &[b"abc", b"def"]);
        // Items sum to 3 or 6 bytes; supply exactly what the header declares.
        let declared: u64 = header["items"].as_array().unwrap().iter().map(|i| i["len"].as_u64().unwrap()).sum();
        input.truncate(4 + serde_json::to_vec(&header).unwrap().len() + declared as usize);
        input.extend(read_req(77, &[(5, b"hello")], None));
        let (exit, out, calls) = run(input);
        assert_eq!(exit, Exit::Clean, "{name}");
        assert_eq!(calls, vec![(77, vec![5], Options::default())], "{name}: only the valid request reaches the handler");
        assert_eq!(out.len(), 3, "{name}: hello, error, result");
        assert_eq!(out[1]["type"], "error", "{name}");
        assert_eq!(kind(&out[1]), "bad-request", "{name}");
        assert!(out[1]["message"].as_str().is_some_and(|m| !m.is_empty()), "{name}");
        assert_eq!(out[2]["type"], "result", "{name}");
        assert_eq!(out[2]["id"], 77, "{name}");
        assert_eq!(out[2]["items"], json!([{"id": 5, "text": "text-5"}]), "{name}");
    }
}

#[test]
fn bad_request_carries_the_request_id_when_known() {
    let h = json!({"type": "read", "id": 31, "items": [{"id": 4, "len": 1}, {"id": 4, "len": 1}]});
    let (_, out, _) = run(request(&h, &[b"a", b"b"]));
    assert_eq!(out[1]["id"], 31);
    let h = json!({"type": "read", "id": "x", "items": [{"id": 4, "len": 1}]});
    let (_, out, _) = run(request(&h, &[b"a"]));
    assert!(out[1]["id"].is_null());
}

// ------------------------------------------------------------------ options

#[test]
fn options_are_typed() {
    let one = |o: Option<Value>| -> Options {
        let Next::Request(r) = read_request(&mut Cursor::new(read_req(1, &[(0, b"x")], o))).unwrap() else {
            panic!("not a request")
        };
        r.options
    };
    assert_eq!(one(None), Options::default());
    assert_eq!(one(Some(json!({}))), Options::default());
    let scale = |s: f64| Options { pixel_scale: Some(s), ..Options::default() };
    assert_eq!(one(Some(json!({"pixel_scale": 0.6667}))), scale(0.6667));
    assert_eq!(one(Some(json!({"pixel_scale": 1}))), scale(1.0));
    assert_eq!(one(Some(json!({"pixel_scale": 0.0001}))), scale(0.0001));
}

#[test]
fn min_pixels_is_an_optional_integer_option() {
    let one = |o: Option<Value>| -> Options {
        let Next::Request(r) = read_request(&mut Cursor::new(read_req(1, &[(0, b"x")], o))).unwrap() else {
            panic!("not a request")
        };
        r.options
    };
    // Absent: the model's floor; the old requests are unchanged.
    assert_eq!(one(Some(json!({"pixel_scale": 0.5}))).min_pixels, None);
    assert_eq!(one(Some(json!({"min_pixels": 56448}))), Options { pixel_scale: None, min_pixels: Some(56448) });
    assert_eq!(one(Some(json!({"pixel_scale": 0.5, "min_pixels": 1}))), Options { pixel_scale: Some(0.5), min_pixels: Some(1) });
    // The model's own floor is the most a request may set.
    assert_eq!(one(Some(json!({"min_pixels": 112_896}))).min_pixels, Some(112_896));
    for (name, value) in [
        ("zero", json!(0)),
        ("negative", json!(-1)),
        ("float", json!(56448.0)),
        ("fraction", json!(100.5)),
        ("string", json!("56448")),
        ("null", json!(null)),
        ("above the model's floor", json!(112_897)),
        ("the model's max_pixels", json!(1_003_520)),
        ("huge", json!(u64::MAX)),
    ] {
        let header = json!({"type": "read", "id": 1, "items": [{"id": 0, "len": 3}], "options": {"min_pixels": value}});
        let mut input = request(&header, &[b"abc"]);
        input.extend(read_req(77, &[(5, b"hello")], None));
        let (exit, out, calls) = run(input);
        assert_eq!(exit, Exit::Clean, "{name}");
        assert_eq!(calls, vec![(77, vec![5], Options::default())], "{name}");
        assert_eq!(kind(&out[1]), "bad-request", "{name}");
    }
}

// --------------------------------------------------------- reply and handler

#[test]
fn reply_items_carry_request_ids_in_order() {
    let ids = [7u64, 3, 99];
    let items: Vec<(u64, &[u8])> = ids.iter().map(|&i| (i, &b"img"[..])).collect();
    let mut out = Vec::new();
    let exit = serve(
        Cursor::new(read_req(u64::MAX, &items, None)),
        &mut out,
        &hello(),
        |_| {},
        |_| vec![ItemResult::Text("alpha".into()), ItemResult::Image("bad png".into()), ItemResult::Truncated],
    );
    assert_eq!(exit, Exit::Clean);
    let f = frames(&out);
    assert_eq!(f[1]["type"], "result");
    assert_eq!(f[1]["id"], u64::MAX);
    assert!(f[1]["seconds"].as_f64().is_some_and(|s| s >= 0.0));
    assert_eq!(
        f[1]["items"],
        json!([
            {"id": 7, "text": "alpha"},
            {"id": 3, "error": "image", "detail": "bad png"},
            {"id": 99, "error": "truncated"},
        ])
    );
    // A truncated item has neither text nor detail.
    assert!(f[1]["items"][2].get("text").is_none());
    assert!(f[1]["items"][2].get("detail").is_none());
}

#[test]
fn engine_errors_carry_their_detail_and_short_handler_output_is_padded() {
    let mut out = Vec::new();
    serve(
        Cursor::new(read_req(1, &[(1, b"a"), (2, b"b"), (3, b"c")], None)),
        &mut out,
        &hello(),
        |_| {},
        |_| vec![ItemResult::Engine("gpu lost".into())],
    );
    let items = frames(&out)[1]["items"].clone();
    assert_eq!(items.as_array().unwrap().len(), 3, "one reply item per request item");
    assert_eq!(items[0], json!({"id": 1, "error": "engine", "detail": "gpu lost"}));
    assert_eq!(items[1]["error"], "engine");
    assert_eq!(items[2]["id"], 3);
}

#[test]
fn handler_is_called_once_per_request_with_every_item() {
    let mut input = read_req(1, &[(10, b"a"), (11, b"bb"), (12, b"ccc"), (13, b"dddd")], Some(json!({"pixel_scale": 0.5})));
    input.extend(read_req(2, &[(0, b"z")], None));
    input.extend(read_req(3, &[(5, b"y"), (6, b"x")], None));
    let (exit, out, calls) = run(input);
    assert_eq!(exit, Exit::Clean);
    assert_eq!(
        calls,
        vec![
            (1, vec![10, 11, 12, 13], Options { pixel_scale: Some(0.5), min_pixels: None }),
            (2, vec![0], Options::default()),
            (3, vec![5, 6], Options::default()),
        ]
    );
    assert_eq!(out.len(), 4);
}

#[test]
fn payload_bytes_reach_the_handler_in_item_order_and_owned() {
    let mut seen: Vec<Vec<u8>> = Vec::new();
    let mut out = Vec::new();
    serve(
        Cursor::new(read_req(1, &[(2, b"first"), (1, b"second!"), (0, b"3")], None)),
        &mut out,
        &hello(),
        |_| {},
        |r: Request| {
            // The handler owns the request: the item bytes move out, uncopied.
            seen = r.items.into_iter().map(|i| i.data).collect();
            vec![ItemResult::Truncated; 3]
        },
    );
    assert_eq!(seen, vec![b"first".to_vec(), b"second!".to_vec(), b"3".to_vec()]);
    assert_eq!(frames(&out)[1]["items"].as_array().map(Vec::len), Some(3), "the reply still names every item");
}

#[test]
fn log_lines_carry_counts_and_no_content() {
    let mut lines: Vec<String> = Vec::new();
    let mut out = Vec::new();
    serve(
        Cursor::new(read_req(17, &[(0, b"a"), (1, b"b"), (2, b"c")], None)),
        &mut out,
        &hello(),
        |m| lines.push(m.to_string()),
        |_| vec![ItemResult::Text("SECRET".into()), ItemResult::Text("SECRET".into()), ItemResult::Image("x".into())],
    );
    assert_eq!(lines.len(), 1);
    assert!(lines[0].starts_with("request 17: 3 items, 2 ok, 1 failed, "), "{}", lines[0]);
    assert!(lines[0].ends_with(" s"));
    assert!(!lines[0].contains("SECRET"));
}

#[test]
fn a_handler_panic_is_answered_marked_exiting_and_ends_the_loop() {
    let first = read_req(5, &[(7, b"a"), (3, b"bb")], None);
    let mut input = first.clone();
    input.extend(read_req(6, &[(1, b"c")], None));
    let mut reader = Cursor::new(input);
    let mut out = Vec::new();
    let mut calls = 0;
    let mut lines: Vec<String> = Vec::new();
    let exit = serve(
        &mut reader,
        &mut out,
        &hello(),
        |m| lines.push(m.to_string()),
        |_| {
            calls += 1;
            panic!("fake engine panic");
        },
    );
    assert_eq!(exit.code(), 3, "exit status after a panic");
    assert_eq!(calls, 1, "no handler call after the panic");
    assert_eq!(reader.position(), first.len() as u64, "no further request read");
    let f = frames(&out);
    assert_eq!(f.len(), 2, "hello and one reply");
    assert_eq!(f[1]["type"], "result");
    assert_eq!(f[1]["id"], 5);
    assert_eq!(f[1]["exiting"], true);
    assert_eq!(
        f[1]["items"],
        json!([
            {"id": 7, "error": "engine", "detail": "engine panicked"},
            {"id": 3, "error": "engine", "detail": "engine panicked"},
        ])
    );
    assert!(lines.iter().all(|l| !l.contains("fake engine panic")), "the panic message is not logged");
}

#[test]
fn replies_without_a_panic_carry_no_exiting_field() {
    let (exit, out, _) = run(read_req(1, &[(0, b"a")], None));
    assert_eq!(exit, Exit::Clean);
    assert!(out[1].get("exiting").is_none(), "{:?}", out[1].as_object().map(|o| o.keys().collect::<Vec<_>>()));
}

#[test]
fn library_results_map_to_item_results() {
    let mapped = map_read_results(vec![
        Ok("hello".into()),
        Err(ReadError::Image("bad header".into())),
        Err(ReadError::Truncated { text: "partial secret text".into() }),
        Err(ReadError::Engine("gpu".into())),
    ]);
    assert_eq!(
        mapped,
        vec![
            ItemResult::Text("hello".into()),
            ItemResult::Image("bad header".into()),
            ItemResult::Truncated,
            ItemResult::Engine("gpu".into()),
        ]
    );
}

// ----------------------------------------------------------------- the hash

struct TempDir(PathBuf);

impl TempDir {
    fn new() -> TempDir {
        static N: AtomicUsize = AtomicUsize::new(0);
        let dir =
            std::env::temp_dir().join(format!("paddle-serve-test-{}-{}", std::process::id(), N.fetch_add(1, Ordering::Relaxed)));
        std::fs::create_dir_all(&dir).unwrap();
        TempDir(dir)
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn fnv(parts: &[&[u8]]) -> String {
    let mut h: u64 = 0xcbf29ce484222325;
    for p in parts {
        for &b in *p {
            h ^= u64::from(b);
            h = h.wrapping_mul(0x100000001b3);
        }
    }
    format!("fnv1a64:{h:016x}")
}

#[test]
fn fnv1a_known_vectors() {
    let mut h = Fnv64::default();
    assert_eq!(h.finish(), 0xcbf29ce484222325);
    h.update(b"a");
    assert_eq!(h.finish(), 0xaf63dc4c8601ec8c);
    let mut h = Fnv64::default();
    h.update(b"foo");
    h.update(b"bar");
    assert_eq!(h.finish(), 0x85944171f73967e8);
}

#[test]
fn model_hash_covers_config_and_the_safetensors_header_only() {
    let t = TempDir::new();
    let config = b"{\"model_type\":\"fake\"}\n";
    let header = br#"{"w":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}}"#;
    let n = (header.len() as u64).to_le_bytes();
    let mut st = n.to_vec();
    st.extend_from_slice(header);
    st.extend_from_slice(&[1, 2, 3, 4]); // tensor data: not hashed
    std::fs::write(t.0.join("config.json"), config).unwrap();
    std::fs::write(t.0.join("model.safetensors"), &st).unwrap();

    let want = fnv(&[config, &n, header]);
    assert_eq!(model_hash(&t.0).unwrap(), want);
    assert!(want.starts_with("fnv1a64:") && want.len() == 8 + 16);

    // Changing the tensor data does not change it; changing the config does.
    let last = st.len() - 1;
    st[last] = 9;
    std::fs::write(t.0.join("model.safetensors"), &st).unwrap();
    assert_eq!(model_hash(&t.0).unwrap(), want);
    std::fs::write(t.0.join("config.json"), b"{\"model_type\":\"other\"}\n").unwrap();
    assert_ne!(model_hash(&t.0).unwrap(), want);
}

#[test]
fn model_hash_errors() {
    let t = TempDir::new();
    // No files.
    assert!(matches!(model_hash(&t.0), Err(HashError::Io { .. })));
    std::fs::write(t.0.join("config.json"), b"{}").unwrap();
    assert!(matches!(model_hash(&t.0), Err(HashError::Io { .. })));
    // Header length above 100 MiB.
    let mut st = (100u64 * 1024 * 1024 + 1).to_le_bytes().to_vec();
    st.extend_from_slice(&[0; 64]);
    std::fs::write(t.0.join("model.safetensors"), &st).unwrap();
    assert!(matches!(model_hash(&t.0), Err(HashError::HeaderTooLarge(n)) if n == 100 * 1024 * 1024 + 1));
    // Exactly 100 MiB is allowed by the limit but this file is shorter than it claims.
    let st = (100u64 * 1024 * 1024).to_le_bytes().to_vec();
    std::fs::write(t.0.join("model.safetensors"), &st).unwrap();
    assert!(matches!(model_hash(&t.0), Err(HashError::ShortHeader { .. })));
    // Shorter than 8 bytes.
    std::fs::write(t.0.join("model.safetensors"), [1, 2, 3]).unwrap();
    assert!(matches!(model_hash(&t.0), Err(HashError::Io { .. })));
    // Huge header length.
    std::fs::write(t.0.join("model.safetensors"), u64::MAX.to_le_bytes()).unwrap();
    assert!(matches!(model_hash(&t.0), Err(HashError::HeaderTooLarge(u64::MAX))));
}

// ------------------------------------------------------------- command line

#[test]
fn command_line() {
    let args = |a: &[&str]| parse_args(a.iter().map(OsString::from));
    assert_eq!(args(&[]), Ok(None));
    assert_eq!(args(&["--model-dir", "/m"]), Ok(Some(PathBuf::from("/m"))));
    assert!(args(&["--model-dir"]).is_err());
    assert!(args(&["--model-dir", "/a", "--model-dir", "/b"]).is_err());
    assert!(args(&["--other"]).is_err());
    assert!(args(&["/m"]).is_err());
    assert!(args(&["--help"]).is_err());
}

// ---------------------------------------------------------- stdin watcher

/// An input whose bytes and end the test decides.
struct Gate(mpsc::Receiver<Vec<u8>>);

impl Read for Gate {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        match self.0.recv() {
            Ok(bytes) => {
                buf[..bytes.len()].copy_from_slice(&bytes);
                Ok(bytes.len())
            }
            Err(_) => Ok(0),
        }
    }
}

#[test]
fn a_watched_input_ends_the_server_a_grace_after_its_end_even_while_it_is_busy() {
    let (feed, gate) = mpsc::channel();
    let (ended_tx, ended) = mpsc::channel();
    let grace = Duration::from_millis(100);
    let mut input = watch_input(Gate(gate), grace, move || ended_tx.send(Instant::now()).unwrap());
    feed.send(b"abc".to_vec()).unwrap();
    let mut buf = [0_u8; 3];
    input.read_exact(&mut buf).unwrap();
    assert_eq!(&buf, b"abc");
    // While the input is open, however long the server is busy: no end.
    assert!(ended.recv_timeout(Duration::from_millis(300)).is_err());
    // The client goes away while the server is busy (it reads no more).
    let closed = Instant::now();
    drop(feed);
    let at = ended.recv_timeout(Duration::from_secs(5)).expect("ended after the grace");
    assert!(at.duration_since(closed) >= grace);
    // A server that reads sees the end.
    let mut rest = Vec::new();
    input.read_to_end(&mut rest).unwrap();
    assert!(rest.is_empty());
}

#[test]
fn the_loop_over_a_watched_input_answers_and_ends_cleanly() {
    let mut bytes = read_req(1, &[(0, b"x")], None);
    bytes.extend(read_req(2, &[(0, b"yz")], None));
    let input = watch_input(Cursor::new(bytes), Duration::from_secs(60), || {});
    let mut out = Vec::new();
    let exit = serve(
        input,
        &mut out,
        &hello(),
        |_| {},
        |r: Request| r.items.iter().map(|i| ItemResult::Text(format!("text-{}", i.id))).collect(),
    );
    assert_eq!(exit, Exit::Clean);
    let out = frames(&out);
    assert_eq!(out.len(), 3);
    assert_eq!(out[2]["id"], 2);
}
