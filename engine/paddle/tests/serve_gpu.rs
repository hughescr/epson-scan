//! End to end: the built `paddle-serve` binary answers two batches with the
//! same texts the library produces in-process for the same crops and options;
//! items over the size or aspect limits fail alone, as `image` errors.
//!
//! Needs the model (default model dir) and a Metal GPU; fails when the model
//! is missing, unless ENGINE_SKIP_GPU_TESTS=1 (then it prints SKIPPED and
//! passes). The server runs with a minimal environment: only HOME, TMPDIR and
//! USER, as the parent `scand` starts it. Recognised text is never printed.

use paddle_engine::api::{Crop, CropImage, ReadError, ReadOptions};
use paddle_engine::serve::{MAX_ITEM_BYTES, MAX_ITEMS, MAX_REQUEST_BYTES, model_hash};
use paddle_engine::{Engine, default_model_dir};
use serde_json::{Value, json};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::Instant;

fn inputs() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("ref/inputs")
}

/// The variables the server gets; everything else is cleared.
const SERVER_ENV: [&str; 3] = ["HOME", "TMPDIR", "USER"];

/// `true` when the model is present. Missing: a failure, or with
/// `ENGINE_SKIP_GPU_TESTS=1` a `SKIPPED:` line and `false`.
fn model_present(model_dir: &Path) -> bool {
    if model_dir.join("model.safetensors").exists() {
        return true;
    }
    if std::env::var_os("ENGINE_SKIP_GPU_TESTS").is_some_and(|v| v == "1") {
        eprintln!("SKIPPED: model missing at {} (ENGINE_SKIP_GPU_TESTS=1)", model_dir.display());
        return false;
    }
    panic!("model missing at {} (set PADDLE_MODEL_DIR); set ENGINE_SKIP_GPU_TESTS=1 to skip the GPU tests", model_dir.display());
}

fn crc32(bytes: &[u8]) -> u32 {
    let mut c = !0u32;
    for &b in bytes {
        c ^= u32::from(b);
        for _ in 0..8 {
            c = if c & 1 != 0 { (c >> 1) ^ 0xedb8_8320 } else { c >> 1 };
        }
    }
    !c
}

/// A PNG declaring `w` x `h` 8-bit RGBA with a few bytes of IDAT only.
fn png_header_only(w: u32, h: u32) -> Vec<u8> {
    let mut v = b"\x89PNG\r\n\x1a\n".to_vec();
    let mut ihdr = w.to_be_bytes().to_vec();
    ihdr.extend_from_slice(&h.to_be_bytes());
    ihdr.extend_from_slice(&[8, 6, 0, 0, 0]);
    for (kind, data) in [(b"IHDR", ihdr), (b"IDAT", vec![0x78, 0x9c, 0x63, 0, 0, 0, 1, 0, 1]), (b"IEND", Vec::new())] {
        v.extend_from_slice(&(data.len() as u32).to_be_bytes());
        let start = v.len();
        v.extend_from_slice(kind);
        v.extend_from_slice(&data);
        let crc = crc32(&v[start..]);
        v.extend_from_slice(&crc.to_be_bytes());
    }
    v
}

/// A real white grey PNG of `w` x `h`.
fn png_grey(w: u32, h: u32) -> Vec<u8> {
    let mut out = Vec::new();
    let mut enc = png::Encoder::new(&mut out, w, h);
    enc.set_color(png::ColorType::Grayscale);
    enc.set_depth(png::BitDepth::Eight);
    let mut wr = enc.write_header().unwrap();
    wr.write_image_data(&vec![255u8; (w * h) as usize]).unwrap();
    wr.finish().unwrap();
    out
}

fn write_request(w: &mut impl Write, id: u64, ids: &[u64], images: &[Vec<u8>], options: Option<Value>) {
    let items: Vec<Value> = ids.iter().zip(images).map(|(i, b)| json!({"id": i, "len": b.len()})).collect();
    let mut h = json!({"type": "read", "id": id, "items": items});
    if let Some(o) = options {
        h["options"] = o;
    }
    let h = serde_json::to_vec(&h).unwrap();
    w.write_all(&(h.len() as u32).to_be_bytes()).unwrap();
    w.write_all(&h).unwrap();
    for b in images {
        w.write_all(b).unwrap();
    }
    w.flush().unwrap();
}

fn read_frame(r: &mut impl Read) -> Value {
    let mut len = [0u8; 4];
    r.read_exact(&mut len).unwrap();
    let mut body = vec![0u8; u32::from_be_bytes(len) as usize];
    r.read_exact(&mut body).unwrap();
    serde_json::from_slice(&body).unwrap()
}

/// What the library returns for the crops, as reply items (`text` or `error`).
fn expected(eng: &Engine, ids: &[u64], images: &[Vec<u8>], opts: &ReadOptions) -> Vec<Value> {
    let crops: Vec<Crop> = images.iter().map(|b| Crop { image: CropImage::Encoded(b.clone()), max_tokens: None }).collect();
    eng.read_crops(&crops, opts)
        .into_iter()
        .zip(ids)
        .map(|(r, id)| match r {
            Ok(text) => json!({"id": id, "text": text}),
            Err(ReadError::Image(_)) => json!({"id": id, "error": "image"}),
            Err(ReadError::Truncated { .. }) => json!({"id": id, "error": "truncated"}),
            Err(ReadError::Engine(_)) => json!({"id": id, "error": "engine"}),
        })
        .collect()
}

/// Compare reply items with the expectation without printing any text.
fn assert_same(batch: &str, got: &Value, want: &[Value]) {
    let got = got["items"].as_array().expect("items");
    assert_eq!(got.len(), want.len(), "{batch}: item count");
    for (i, (g, w)) in got.iter().zip(want).enumerate() {
        assert_eq!(g["id"], w["id"], "{batch}: id of item {i}");
        assert_eq!(g.get("error").and_then(Value::as_str), w.get("error").and_then(Value::as_str), "{batch}: error of item {i}");
        let same = g.get("text") == w.get("text");
        let (gl, wl) = (g.get("text").and_then(Value::as_str).map(str::len), w.get("text").and_then(Value::as_str).map(str::len));
        assert!(same, "{batch}: text of item {i} differs (server {gl:?} bytes, library {wl:?} bytes)");
    }
}

#[test]
fn server_matches_the_library_over_two_batches() {
    let model_dir = default_model_dir();
    if !model_present(&model_dir) {
        return;
    }
    let read = |name: &str| std::fs::read(inputs().join(name)).unwrap();
    // Batch 1 mixes good crops with a header declaring 50000 x 50000 (over the
    // side limit, refused before any allocation) and a 6000 x 28 strip (214:1,
    // over the processor's 200:1): each fails alone, the others are read.
    let mut batch1: Vec<Vec<u8>> = ["amounts.png", "codes.png"].iter().map(|n| read(n)).collect();
    batch1.push(png_header_only(50_000, 50_000));
    batch1.push(read("line.png"));
    batch1.push(png_grey(6000, 28));
    let batch2: Vec<Vec<u8>> = ["paragraph.png", "small_print.png", "word.png"].iter().map(|n| read(n)).collect();
    let (ids1, ids2) = ([10u64, 4, 7, 99, 8], [0u64, 1, 2]);

    let t = Instant::now();
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_paddle-serve"));
    cmd.env_clear();
    for k in SERVER_ENV {
        if let Some(v) = std::env::var_os(k) {
            cmd.env(k, v);
        }
    }
    let mut child = cmd
        .arg("--model-dir")
        .arg(&model_dir)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn paddle-serve");
    let mut stdin = child.stdin.take().unwrap();
    let mut stdout = child.stdout.take().unwrap();

    let hello = read_frame(&mut stdout);
    assert_eq!(hello["type"], "hello");
    assert_eq!(hello["protocol"], 1);
    assert_eq!(hello["engine"], "paddle");
    assert_eq!(hello["model"]["hash"].as_str(), Some(model_hash(&model_dir).unwrap().as_str()), "model hash");
    let dir = hello["model"]["dir"].as_str().expect("model dir");
    assert_eq!(Path::new(dir), std::fs::canonicalize(&model_dir).unwrap());
    assert_eq!(hello["limits"]["max_items"], MAX_ITEMS);
    assert_eq!(hello["limits"]["max_item_bytes"], MAX_ITEM_BYTES);
    assert_eq!(hello["limits"]["max_request_bytes"], MAX_REQUEST_BYTES);

    write_request(&mut stdin, 1, &ids1, &batch1, None);
    let r1 = read_frame(&mut stdout);
    assert_eq!(r1["type"], "result", "batch 1: {}", r1["kind"]);
    assert_eq!(r1["id"], 1);
    assert!(r1.get("exiting").is_none(), "no exiting field without a panic");
    for (i, want) in [(2, "a side above 40000 px"), (4, "aspect ratio above 200:1")] {
        let it = &r1["items"][i];
        assert_eq!(it["error"], "image", "batch 1 item {i}");
        assert!(it["detail"].as_str().is_some_and(|d| d.contains(want)), "batch 1 item {i}: {}", it["detail"]);
    }

    write_request(&mut stdin, 2, &ids2, &batch2, Some(json!({"pixel_scale": 0.6667})));
    let r2 = read_frame(&mut stdout);
    assert_eq!(r2["type"], "result", "batch 2: {}", r2["kind"]);
    assert_eq!(r2["id"], 2);

    // A request the server must refuse without dying, then a clean close.
    write_request(&mut stdin, 3, &[1, 1], &batch1[..2], None);
    let bad = read_frame(&mut stdout);
    assert_eq!(bad["type"], "error");
    assert_eq!(bad["kind"], "bad-request");
    assert_eq!(bad["id"], 3);

    drop(stdin);
    let status = child.wait().expect("wait");
    assert_eq!(status.code(), Some(0), "exit status after stdin closed");
    let mut rest = Vec::new();
    stdout.read_to_end(&mut rest).unwrap();
    assert!(rest.is_empty(), "no frames after the last reply");
    let mut err = String::new();
    child.stderr.take().unwrap().read_to_string(&mut err).unwrap();
    let served = t.elapsed().as_secs_f64();

    // stderr: counts and seconds only.
    assert!(err.lines().all(|l| l.starts_with("paddle-serve: ")), "stderr lines carry the program name");
    assert!(err.contains("request 1: 5 items, 3 ok, 2 failed"), "stderr: {err}");
    assert!(err.contains("request 2: 3 items, 3 ok, 0 failed"), "stderr: {err}");
    for r in [&r1, &r2] {
        for it in r["items"].as_array().unwrap() {
            let text = it["text"].as_str().unwrap_or_default();
            assert!(text.len() < 8 || !err.contains(text), "recognised text on stderr");
        }
    }

    // The library, in-process (after the server has exited: one GPU user at a time).
    let eng = Engine::load(&model_dir).expect("load engine");
    let want1 = expected(&eng, &ids1, &batch1, &ReadOptions::default());
    let want2 = expected(&eng, &ids2, &batch2, &ReadOptions { pixel_scale: Some(0.6667), ..ReadOptions::default() });
    assert_same("batch 1", &r1, &want1);
    assert_same("batch 2", &r2, &want2);
    let good1 = [&want1[0], &want1[1], &want1[3]];
    for w in good1.into_iter().chain(&want2) {
        assert!(
            w.get("text").is_some_and(|t| t.as_str().is_some_and(|s| !s.is_empty())),
            "the library read every synthetic crop"
        );
    }
    eprintln!("serve_gpu: two batches through the server in {served:.1} s");
}
