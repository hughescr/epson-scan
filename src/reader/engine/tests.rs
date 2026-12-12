//! The engine client's pure parts: the model hash, the resolution options,
//! frames, the hello check and reply validation. No process is started
//! (`tests/engine_reader.rs` runs a fake server).

use std::io::Cursor;
use std::path::{Path, PathBuf};

use serde_json::json;

use super::*;

#[test]
fn fnv1a64_matches_the_published_test_vectors() {
    assert_eq!(Fnv::new().finish(), 0xcbf2_9ce4_8422_2325);
    let mut h = Fnv::new();
    h.update(b"a");
    assert_eq!(h.finish(), 0xaf63_dc4c_8601_ec8c);
    let mut h = Fnv::new();
    h.update(b"foo");
    assert_eq!(h.finish(), 0xdcb2_7518_fed9_d577);
}

struct Dir(PathBuf);

impl Dir {
    fn new(tag: &str) -> Self {
        let path =
            std::env::temp_dir().join(format!("scand-engine-unit-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&path);
        std::fs::create_dir_all(&path).unwrap();
        Self(path)
    }

    fn write(&self, name: &str, bytes: &[u8]) {
        std::fs::write(self.0.join(name), bytes).unwrap();
    }
}

impl Drop for Dir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn safetensors(header: &[u8], weights: &[u8]) -> Vec<u8> {
    let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
    bytes.extend_from_slice(header);
    bytes.extend_from_slice(weights);
    bytes
}

#[test]
fn the_model_hash_covers_the_config_and_the_tensor_header_only() {
    let dir = Dir::new("hash");
    dir.write("config.json", b"{\"a\":1}");
    dir.write("model.safetensors", &safetensors(b"{\"t\":0}", b"weights"));
    let first = model_hash(&dir.0).unwrap();
    // config.json, then the 8 length bytes and the header.
    let mut h = Fnv::new();
    h.update(b"{\"a\":1}");
    h.update(&safetensors(b"{\"t\":0}", b""));
    assert_eq!(first, format!("fnv1a64:{:016x}", h.finish()));
    // The weights are not hashed; the header and the config are.
    dir.write(
        "model.safetensors",
        &safetensors(b"{\"t\":0}", b"other weights"),
    );
    assert_eq!(model_hash(&dir.0).unwrap(), first);
    dir.write("model.safetensors", &safetensors(b"{\"t\":1}", b"weights"));
    assert_ne!(model_hash(&dir.0).unwrap(), first);
    dir.write("model.safetensors", &safetensors(b"{\"t\":0}", b"weights"));
    dir.write("config.json", b"{\"a\":2}");
    assert_ne!(model_hash(&dir.0).unwrap(), first);
}

#[test]
fn a_model_hash_names_what_is_missing_or_wrong() {
    let dir = Dir::new("hash-bad");
    let error = model_hash(&dir.0).unwrap_err();
    assert!(error.contains("config.json"), "{error}");
    dir.write("config.json", b"{}");
    let error = model_hash(&dir.0).unwrap_err();
    assert!(error.contains("model.safetensors"), "{error}");
    // A header length past the limit, or past the end of the file.
    let mut huge = (200u64 << 20).to_le_bytes().to_vec();
    huge.extend_from_slice(b"{}");
    dir.write("model.safetensors", &huge);
    assert!(model_hash(&dir.0).is_err());
    dir.write("model.safetensors", &100u64.to_le_bytes());
    assert!(model_hash(&dir.0).is_err());
    dir.write("model.safetensors", b"abc");
    assert!(model_hash(&dir.0).is_err());
}

#[test]
fn the_paddle_scale_caps_the_resolution_and_never_enlarges() {
    let close = |a: Option<f64>, b: f64| a.is_some_and(|a| (a - b).abs() < 1e-12);
    assert!(close(pixel_scale(200, 300.0), 200.0 / 300.0));
    assert!(close(pixel_scale(200, 600.0), 1.0 / 3.0));
    assert_eq!(pixel_scale(200, 200.0), None);
    assert_eq!(pixel_scale(200, 150.0), None);
    assert_eq!(pixel_scale(200, f64::NAN), None);
    assert_eq!(pixel_scale(200, 0.0), None);
    assert_eq!(pixel_scale(200, -300.0), None);
}

#[test]
fn engine_kinds_know_their_programs_models_and_scopes() {
    assert_eq!(EngineKind::parse("paddle"), Some(EngineKind::Paddle));
    assert_eq!(EngineKind::parse("ovis"), Some(EngineKind::Ovis));
    assert_eq!(EngineKind::parse("Paddle"), None);
    assert_eq!(EngineKind::Paddle.program(), "paddle-serve");
    assert_eq!(EngineKind::Ovis.program(), "ovis-serve");
    assert_eq!(EngineKind::Paddle.scope(), Scope::Block);
    assert_eq!(EngineKind::Ovis.scope(), Scope::Page);
    assert_eq!(EngineKind::Paddle.batch_limit(), 48);
    assert_eq!(EngineKind::Ovis.batch_limit(), 64);
    let home = Path::new("/Users/Shared");
    assert_eq!(
        EngineKind::Paddle.default_model_dir(Some(home)),
        Some(PathBuf::from(
            "/Users/Shared/.lmstudio/models/mlx-community/PaddleOCR-VL-1.8-8bit"
        ))
    );
    assert_eq!(
        EngineKind::Ovis.default_model_dir(Some(home)),
        Some(PathBuf::from(
            "/Users/Shared/.lmstudio/models/sahilchachra/ovisocr2-int8-mlx"
        ))
    );
    assert_eq!(EngineKind::Ovis.default_model_dir(None), None);
}

fn frame(bytes: &[u8]) -> Vec<u8> {
    let mut out = u32::try_from(bytes.len()).unwrap().to_be_bytes().to_vec();
    out.extend_from_slice(bytes);
    out
}

#[test]
fn frames_are_read_within_their_limit() {
    let mut two = frame(br#"{"type":"hello"}"#);
    two.extend(frame(br#"{"type":"result"}"#));
    let mut input = Cursor::new(two);
    assert!(matches!(read_frame(&mut input, 1024), Frame::Json(v) if v["type"] == "hello"));
    assert!(matches!(read_frame(&mut input, 1024), Frame::Json(v) if v["type"] == "result"));
    assert!(matches!(read_frame(&mut input, 1024), Frame::Eof));

    // Over the limit: refused from the length alone.
    let mut input = Cursor::new(frame(&[b' '; 100]));
    assert!(matches!(read_frame(&mut input, 99), Frame::TooLarge(99)));
    // Cut short in the length or in the header.
    let malformed = |bytes: Vec<u8>| {
        matches!(
            read_frame(&mut Cursor::new(bytes), 1024),
            Frame::Malformed(_)
        )
    };
    assert!(malformed(vec![0, 0]));
    let mut cut = frame(br#"{"type":"result"}"#);
    cut.truncate(10);
    assert!(malformed(cut));
    // Not JSON, or not an object.
    assert!(malformed(frame(b"hello")));
    assert!(malformed(frame(b"[1]")));
    assert!(malformed(frame(b"")));
}

#[test]
fn a_request_header_lists_every_item_in_order() {
    let header = request_header(7, &[(3, 10), (9, 2)], &json!({"max_pixels": 4_194_304}));
    let (length, body) = header.split_at(4);
    assert_eq!(
        u32::from_be_bytes(length.try_into().unwrap()) as usize,
        body.len()
    );
    let value: serde_json::Value = serde_json::from_slice(body).unwrap();
    assert_eq!(
        value,
        json!({"type": "read", "id": 7,
               "items": [{"id": 3, "len": 10}, {"id": 9, "len": 2}],
               "options": {"max_pixels": 4_194_304}})
    );
}

#[test]
fn hinted_headers_carry_the_hints_that_fit_and_nothing_else_changes() {
    let options = json!({"max_pixels": 4_194_304, "spec": true});
    let items = [(0, 5), (1, 6), (2, 7)];
    let body = |frame: &[u8]| -> serde_json::Value { serde_json::from_slice(&frame[4..]).unwrap() };
    // No hints: the plain header.
    assert_eq!(
        request_header_hinted(1, &items, &[], &options),
        request_header(1, &items, &options)
    );
    // Hints where given, escaped as JSON; none for `None`.
    let v = body(&request_header_hinted(
        1,
        &items,
        &[Some("a \"b\"\n\u{0}"), None, Some("c")],
        &options,
    ));
    assert_eq!(v["items"][0]["hint_text"], "a \"b\"\n\u{0}");
    assert!(v["items"][1].get("hint_text").is_none());
    assert_eq!(v["items"][2]["hint_text"], "c");
    assert_eq!(v["items"][2]["len"], 7);
    // Cut to the item bound at a character boundary.
    let long = "\u{e9}".repeat(MAX_HINT_BYTES);
    let v = body(&request_header_hinted(
        1,
        &items[..1],
        &[Some(&long)],
        &options,
    ));
    let sent = v["items"][0]["hint_text"].as_str().unwrap();
    assert_eq!(sent.len(), MAX_HINT_BYTES);
    assert!(long.starts_with(sent));
    // The header bound: the hints that fit, in item order, then none.
    let many: Vec<(u64, u64)> = (0..64).map(|i| (i, 1)).collect();
    let quotes = "\"".repeat(MAX_HINT_BYTES);
    let hints: Vec<Option<&str>> = vec![Some(quotes.as_str()); 64];
    let frame = request_header_hinted(1, &many, &hints, &options);
    assert!(
        frame.len() - 4 <= MAX_HEADER_BYTES,
        "{} bytes",
        frame.len() - 4
    );
    let v = body(&frame);
    let with: Vec<bool> = v["items"]
        .as_array()
        .unwrap()
        .iter()
        .map(|i| i.get("hint_text").is_some())
        .collect();
    let fit = with.iter().take_while(|&&w| w).count();
    assert!(
        fit > 0 && fit < 64 && with[fit..].iter().all(|&w| !w),
        "{fit}"
    );
    assert_eq!(v["items"].as_array().unwrap().len(), 64);
}

#[test]
fn hints_are_cut_at_character_boundaries() {
    assert_eq!(cut_hint("abc", 5), "abc");
    assert_eq!(cut_hint("abc", 2), "ab");
    assert_eq!(cut_hint("a\u{e9}", 2), "a");
    assert_eq!(cut_hint("\u{1f600}", 3), "");
}

#[test]
fn the_spec_flags_exclude_each_other() {
    assert_eq!(spec_flag("--ovis-spec", None), Ok(Some(true)));
    assert_eq!(spec_flag("--no-ovis-spec", None), Ok(Some(false)));
    assert_eq!(spec_flag("--ovis-spec", Some(true)), Ok(Some(true)));
    assert_eq!(spec_flag("--other", Some(true)), Ok(None));
    assert!(spec_flag("--ovis-spec", Some(false)).is_err());
    assert!(spec_flag("--no-ovis-spec", Some(true)).is_err());
}

fn hello(engine: &str, protocol: u64, hash: &str) -> serde_json::Value {
    json!({"type": "hello", "protocol": protocol, "engine": engine,
           "model": {"dir": "/m", "hash": hash},
           "limits": {"max_items": 256, "max_item_bytes": 67_108_864_u64,
                      "max_request_bytes": 1_073_741_824_u64}})
}

#[test]
fn a_hello_must_name_the_engine_the_protocol_and_the_model() {
    let hash = "fnv1a64:0000000000000001";
    let ok = check_hello(
        &hello("paddle", 1, hash),
        EngineKind::Paddle,
        Some(hash),
        48,
    );
    let limits = Limits {
        items: 48,
        item_bytes: MAX_ITEM_BYTES,
        request_bytes: MAX_REQUEST_BYTES,
    };
    assert_eq!(ok, Ok(limits));
    assert_eq!(
        check_hello(&hello("paddle", 1, hash), EngineKind::Paddle, None, 48),
        Ok(limits)
    );
    for (value, word) in [
        (hello("ovis", 1, hash), "engine"),
        (hello("paddle", 2, hash), "protocol"),
        (hello("paddle", 1, "fnv1a64:0000000000000002"), "model"),
        (
            json!({"type": "error", "kind": "load", "message": "no weights"}),
            "load",
        ),
        (json!({"type": "result"}), "hello"),
    ] {
        let error = check_hello(&value, EngineKind::Paddle, Some(hash), 48).unwrap_err();
        assert!(error.contains(word), "{word}: {error}");
    }
    // A server that takes fewer items than one batch is not usable.
    let mut small = hello("paddle", 1, hash);
    small["limits"]["max_items"] = json!(8);
    assert!(check_hello(&small, EngineKind::Paddle, Some(hash), 48).is_err());
}

#[test]
fn a_hello_lists_the_optional_options_the_server_accepts() {
    let hash = "fnv1a64:0000000000000001";
    // A server from before the list: none, and its hello is still a hello.
    let old = hello("paddle", 1, hash);
    assert_eq!(hello_options(&old), Vec::<String>::new());
    assert!(check_hello(&old, EngineKind::Paddle, Some(hash), 48).is_ok());
    let mut new = hello("paddle", 1, hash);
    new["options"] = json!(["min_pixels"]);
    assert_eq!(hello_options(&new), ["min_pixels"]);
    assert!(check_hello(&new, EngineKind::Paddle, Some(hash), 48).is_ok());
    // Anything else in the field names nothing.
    for bad in [
        json!(null),
        json!("min_pixels"),
        json!({"min_pixels": true}),
    ] {
        new["options"] = bad;
        assert!(hello_options(&new).is_empty());
    }
    new["options"] = json!([1, null, "min_pixels"]);
    assert_eq!(hello_options(&new), ["min_pixels"]);
}

#[test]
fn a_hello_must_carry_every_limit_and_its_lower_limits_are_kept() {
    let hash = "fnv1a64:0000000000000001";
    for name in ["max_items", "max_item_bytes", "max_request_bytes"] {
        for bad in [json!(null), json!(0), json!(-1), json!("8"), json!(1.5)] {
            let mut value = hello("paddle", 1, hash);
            value["limits"][name] = bad.clone();
            let error = check_hello(&value, EngineKind::Paddle, Some(hash), 4).unwrap_err();
            assert!(error.contains(name), "{name} = {bad}: {error}");
        }
        let mut value = hello("paddle", 1, hash);
        value["limits"].as_object_mut().unwrap().remove(name);
        assert!(check_hello(&value, EngineKind::Paddle, Some(hash), 4).is_err());
    }
    let mut value = hello("paddle", 1, hash);
    value["limits"] = json!({"max_items": 6, "max_item_bytes": 1000, "max_request_bytes": 5000});
    assert_eq!(
        check_hello(&value, EngineKind::Paddle, Some(hash), 4),
        Ok(Limits {
            items: 4,
            item_bytes: 1000,
            request_bytes: 5000
        })
    );
    // Limits above this client's own are capped at its own.
    value["limits"] = json!({"max_items": 6, "max_item_bytes": u64::MAX,
                             "max_request_bytes": u64::MAX});
    let limits = check_hello(&value, EngineKind::Paddle, Some(hash), 4).unwrap();
    assert_eq!(
        (limits.item_bytes, limits.request_bytes),
        (MAX_ITEM_BYTES, MAX_REQUEST_BYTES)
    );
}

#[test]
fn a_reply_maps_each_item_by_its_id() {
    let reply = json!({"type": "result", "id": 5, "items": [
        {"id": 2, "text": "two"},
        {"id": 7, "error": "image", "detail": "not a PNG"},
        {"id": 4, "error": "truncated"},
        {"id": 9, "error": "engine", "detail": "GPU"},
    ]});
    let parsed = parse_reply(&reply, 5, &[2, 7, 4, 9]).unwrap();
    assert!(!parsed.exiting);
    let results = parsed.results;
    assert_eq!(results[0], Ok("two".to_owned()));
    assert!(matches!(&results[1], Err(ReadError::Engine(m)) if m.contains("not a PNG")));
    assert!(matches!(results[2], Err(ReadError::Truncated(_))));
    assert!(matches!(&results[3], Err(ReadError::Engine(m)) if m.contains("GPU")));

    // Items in another order are still matched by id.
    let shuffled = json!({"type": "result", "id": 5, "items": [
        {"id": 4, "text": "four"}, {"id": 2, "text": "two"},
    ]});
    let results = parse_reply(&shuffled, 5, &[2, 4]).unwrap().results;
    assert_eq!(results, vec![Ok("two".to_owned()), Ok("four".to_owned())]);

    // A reading over the limit fails alone.
    let long = json!({"type": "result", "id": 1, "items": [
        {"id": 0, "text": "x".repeat(crate::reader::sanitise::MAX_READING + 1)},
        {"id": 1, "text": "fine"},
    ]});
    let results = parse_reply(&long, 1, &[0, 1]).unwrap().results;
    assert!(matches!(results[0], Err(ReadError::TooLarge(_))));
    assert_eq!(results[1], Ok("fine".to_owned()));

    // A server whose engine panicked says so; its items are errors.
    let exiting = json!({"type": "result", "id": 1, "exiting": true, "items": [
        {"id": 0, "error": "engine", "detail": "engine panicked"},
    ]});
    let parsed = parse_reply(&exiting, 1, &[0]).unwrap();
    assert!(parsed.exiting);
    assert!(matches!(&parsed.results[0], Err(ReadError::Engine(_))));
}

#[test]
fn a_reply_that_breaks_the_protocol_fails_the_whole_batch() {
    let bad = [
        // Another request's reply.
        json!({"type": "result", "id": 6, "items": [{"id": 1, "text": "a"}]}),
        // An id that was not asked for, one missing, one twice.
        json!({"type": "result", "id": 5, "items": [{"id": 2, "text": "a"}]}),
        json!({"type": "result", "id": 5, "items": []}),
        json!({"type": "result", "id": 5, "items": [{"id": 1, "text": "a"}, {"id": 1, "text": "b"}]}),
        // Neither text nor error, both, or an unknown error kind.
        json!({"type": "result", "id": 5, "items": [{"id": 1}]}),
        json!({"type": "result", "id": 5, "items": [{"id": 1, "text": "a", "error": "image"}]}),
        json!({"type": "result", "id": 5, "items": [{"id": 1, "error": "gremlins"}]}),
        json!({"type": "result", "id": 5}),
        json!({"type": "hello"}),
        // Each of text and error is checked on its own: present with the
        // wrong type is not absent.
        json!({"type": "result", "id": 5, "items": [{"id": 1, "text": 7}]}),
        json!({"type": "result", "id": 5, "items": [{"id": 1, "text": null}]}),
        json!({"type": "result", "id": 5, "items": [{"id": 1, "text": "a", "error": null}]}),
        json!({"type": "result", "id": 5, "items": [{"id": 1, "text": null, "error": "image"}]}),
        json!({"type": "result", "id": 5, "items": [{"id": 1, "error": 3}]}),
        json!({"type": "result", "id": 5, "items": [{"id": 1, "error": "image", "detail": 3}]}),
        json!({"type": "result", "id": 5, "exiting": "yes", "items": [{"id": 1, "text": "a"}]}),
    ];
    for reply in &bad {
        let error = parse_reply(reply, 5, &[1]).unwrap_err();
        assert!(
            matches!(error, ReadError::Malformed(_)),
            "{reply}: {error:?}"
        );
    }
    let refused = json!({"type": "error", "id": 5, "kind": "bad-request", "message": "no"});
    assert!(matches!(
        parse_reply(&refused, 5, &[1]),
        Err(ReadError::Protocol(_))
    ));
}

/// All requests of `sizes` under `limits`, as [`next_request`] makes them
/// one after another: the positions sent, and the positions passed over.
fn plan(sizes: &[usize], limits: Limits) -> (Vec<Vec<usize>>, Vec<usize>) {
    let (mut requests, mut too_large, mut at) = (Vec::new(), Vec::new(), 0);
    while at < sizes.len() {
        let next = next_request(&sizes[at..], limits);
        assert!(next.taken > 0);
        too_large.extend(next.too_large.iter().map(|n| n + at));
        if !next.send.is_empty() {
            requests.push(next.send.iter().map(|n| n + at).collect());
        }
        at += next.taken;
    }
    (requests, too_large)
}

#[test]
fn requests_are_split_by_count_and_by_bytes_within_the_servers_limits() {
    let limits = |items, item_bytes, request_bytes| Limits {
        items,
        item_bytes,
        request_bytes,
    };
    let sizes = [10, 10, 10, 10, 10];
    let (requests, none) = plan(&sizes, limits(2, 100, 1000));
    assert_eq!(requests, [vec![0, 1], vec![2, 3], vec![4]]);
    assert!(none.is_empty());
    assert_eq!(
        plan(&sizes, limits(48, 100, 25)).0,
        plan(&sizes, limits(2, 100, 1000)).0
    );
    assert_eq!(plan(&sizes, limits(48, 100, 1000)).0, [vec![0, 1, 2, 3, 4]]);
    assert!(plan(&[], limits(48, 100, 1000)).0.is_empty());
    // One item over the request budget but within the item limit goes alone.
    assert_eq!(
        plan(&[5, 50, 5], limits(48, 100, 20)).0,
        [vec![0], vec![1], vec![2]]
    );
    // An item over the server's item limit is passed over, and fails alone.
    let (requests, too_large) = plan(&[5, 500, 5, 5], limits(48, 100, 1000));
    assert_eq!(requests, [vec![0, 2, 3]]);
    assert_eq!(too_large, [1]);
}

#[test]
fn a_frame_that_repeats_a_key_breaks_the_protocol() {
    for json in [
        r#"{"type":"result","type":"hello"}"#,
        r#"{"items":[{"id":1,"text":"a","text":"b"}]}"#,
        r#"{"ab":1,"ab":2}"#,
        r#"{"x":{"k":1},"y":[{"k":1,"k":2}]}"#,
    ] {
        assert!(has_duplicate_keys(json.as_bytes()), "{json}");
        let read = read_frame(&mut Cursor::new(frame(json.as_bytes())), 1024);
        assert!(matches!(read, Frame::Malformed(_)), "{json}: {read:?}");
    }
    for json in [
        r#"{"a":{"b":1},"b":2}"#,
        r#"{"a":"\"a\"","b":["a","a"],"c":{"a":1}}"#,
        r#"{"items":[{"id":1,"text":"a"},{"id":2,"text":"a"}]}"#,
        r#"{"k":"x\\","l":1}"#,
    ] {
        assert!(!has_duplicate_keys(json.as_bytes()), "{json}");
    }
}

/// Counts the bytes read through it.
struct Counted<R> {
    inner: R,
    read: Arc<std::sync::atomic::AtomicUsize>,
}

impl<R: Read> Read for Counted<R> {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        let n = self.inner.read(buf)?;
        self.read.fetch_add(n, std::sync::atomic::Ordering::SeqCst);
        Ok(n)
    }
}

#[test]
fn the_stdout_reader_holds_at_most_one_frame_and_stops_at_an_unasked_second() {
    let one = frame(br#"{"type":"result","id":0,"items":[]}"#);
    let mut stream = Vec::new();
    for _ in 0..1000 {
        stream.extend_from_slice(&one);
    }
    let read = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let input = Counted {
        inner: Cursor::new(stream),
        read: Arc::clone(&read),
    };
    let (sender, frames) = mpsc::sync_channel(1);
    // Nobody receives: the first frame waits, the second ends the reader.
    let reader = thread::spawn(move || pump(input, &sender));
    reader.join().unwrap();
    assert_eq!(
        read.load(std::sync::atomic::Ordering::SeqCst),
        2 * one.len()
    );
    assert!(matches!(frames.try_recv(), Ok(Frame::Json(_))));
    assert!(matches!(frames.try_recv(), Err(TryRecvError::Disconnected)));
}

#[test]
fn a_poisoned_reader_discards_its_server() {
    let mut child = Command::new("/bin/sh")
        .args(["-c", "sleep 600"])
        .stdin(Stdio::piped())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .process_group(0)
        .spawn()
        .unwrap();
    let stdin = child.stdin.take().unwrap();
    let pid = rustix::process::Pid::from_raw(i32::try_from(child.id()).unwrap()).unwrap();
    let (_sender, frames) = mpsc::sync_channel(1);
    let reader = Arc::new(EngineReader::new(
        EngineKind::Paddle,
        "/nonexistent",
        Vec::new(),
    ));
    reader.lock_state().server = Some(Server {
        group: Group::new(child),
        stdin,
        frames,
        tail: Arc::new(Mutex::new(Vec::new())),
        limits: Limits {
            items: 48,
            item_bytes: 1,
            request_bytes: 1,
        },
        options: Vec::new(),
    });
    // A panic while the state is held, as a bug in a batch would.
    let holder = Arc::clone(&reader);
    let panicked = thread::spawn(move || {
        let _state = holder.state.lock().unwrap();
        panic!("a bug in a batch");
    })
    .join();
    assert!(panicked.is_err());
    assert!(reader.state.is_poisoned());
    let state = reader.lock_state();
    assert!(state.server.is_none(), "a poisoned state kept its server");
    assert_eq!(state.failures, 1);
    drop(state);
    assert!(!reader.state.is_poisoned());
    // The server's group was killed (and the leader reaped).
    assert!(rustix::process::test_kill_process(pid).is_err());
}
