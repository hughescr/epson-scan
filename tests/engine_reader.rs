//! The local engine readers (`engine:paddle`, `engine:ovis`) against a fake
//! engine server, with no GPU and no model.
//!
//! The fake server is this test binary itself: started through a symlink
//! named `paddle-serve` or `ovis-serve` (as `scand` starts the real ones), it
//! speaks the engine protocol on stdin and stdout instead of running tests.
//! What it does is set by a `fake-mode` file in the model directory it is
//! given, and it appends what happened (`start`, `request`) to a `fake-log`
//! file there, so the tests can count processes and requests. The binary has
//! its own `main` (`harness = false` in `Cargo.toml`) so that a server run
//! never prints a test harness banner on its stdout.

use std::ffi::OsString;
use std::fs;
use std::io::{self, Read, Write};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Duration, Instant};

use scand::imageio::PixelRect;
use scand::pipeline::cli::{parse_args, run_with};
use scand::pipeline::crop::Cutter;
use scand::pipeline::{Options, PreparedPage, prepare_with};
use scand::reader::engine::{EngineKind, EngineOptions, EngineReader, model_hash};
use scand::reader::{
    BatchItem, PageHint, ReadError, Reader, ReaderSpec, Scope, SpecError, SpecOptions, distinct,
    parse_spec_with_engines,
};
use scand::vision::{self, Point, Rect};
use serde_json::{Value, json};

/// A spec parsed with these engine settings and the default others.
fn parse_spec(spec: &str, engines: &EngineOptions) -> Result<ReaderSpec, SpecError> {
    parse_spec_with_engines(spec, &SpecOptions::default(), engines)
}

// ---- the fake server ---------------------------------------------------------

/// Run as the fake server if this process was started as one.
fn fake_dispatch(args: &[OsString]) -> Option<ExitCode> {
    let program = Path::new(args.first()?);
    let name = program.file_name()?.to_str()?;
    if args.get(1).is_some_and(|a| a == "--fake-sleeper") {
        std::thread::sleep(Duration::from_secs(600));
        return Some(ExitCode::SUCCESS);
    }
    let engine = match name {
        "paddle-serve" => "paddle",
        "ovis-serve" => "ovis",
        _ => return None,
    };
    let model = match (args.get(1).and_then(|a| a.to_str()), args.get(2)) {
        (Some("--model-dir"), Some(dir)) => PathBuf::from(dir),
        _ => return Some(ExitCode::from(2)),
    };
    // How it was started: argv[0], the executable, and the names of its
    // environment variables (never their values).
    let mut env: Vec<String> = std::env::vars_os()
        .map(|(name, _)| name.to_string_lossy().into_owned())
        .collect();
    env.sort();
    log(&model, &format!("{engine} argv0 {}", program.display()));
    log(
        &model,
        &format!(
            "{engine} exe {}",
            std::env::current_exe().unwrap().display()
        ),
    );
    log(&model, &format!("{engine} env {}", env.join(" ")));
    Some(fake_server(engine, &model))
}

/// Read one frame's header (the JSON) and nothing after it.
fn read_header(input: &mut impl Read) -> Option<Value> {
    let mut length = [0u8; 4];
    input.read_exact(&mut length).ok()?;
    let mut header = vec![0u8; u32::from_be_bytes(length) as usize];
    input.read_exact(&mut header).ok()?;
    serde_json::from_slice(&header).ok()
}

/// The ids of a request header's items.
fn ids_of(header: &Value) -> Vec<Value> {
    header["items"]
        .as_array()
        .map(|items| items.iter().map(|i| i["id"].clone()).collect())
        .unwrap_or_default()
}

fn log(model: &Path, line: &str) {
    let mut file = fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(model.join("fake-log"))
        .unwrap();
    writeln!(file, "{line}").unwrap();
}

fn write_frame(out: &mut impl Write, value: &Value) {
    let bytes = value.to_string().into_bytes();
    out.write_all(&u32::try_from(bytes.len()).unwrap().to_be_bytes())
        .unwrap();
    out.write_all(&bytes).unwrap();
    out.flush().unwrap();
}

/// One request: its header (parsed, and as the bytes received) and the item
/// images.
fn read_request(input: &mut impl Read) -> Option<(Value, String, Vec<Vec<u8>>)> {
    let mut length = [0u8; 4];
    input.read_exact(&mut length).ok()?;
    let mut raw = vec![0u8; u32::from_be_bytes(length) as usize];
    input.read_exact(&mut raw).ok()?;
    let header: Value = serde_json::from_slice(&raw).ok()?;
    let mut images = Vec::new();
    for item in header["items"].as_array()? {
        let mut image = vec![0u8; usize::try_from(item["len"].as_u64()?).ok()?];
        input.read_exact(&mut image).ok()?;
        images.push(image);
    }
    Some((header, String::from_utf8_lossy(&raw).into_owned(), images))
}

/// The answer of the `echo` mode to one image: its bytes as text, or the
/// error its first bytes ask for.
fn echo_item(id: &Value, image: &[u8]) -> Value {
    let text = String::from_utf8_lossy(image);
    if let Some(detail) = text.strip_prefix("ERR:") {
        json!({"id": id, "error": "image", "detail": detail})
    } else if text == "TRUNC" {
        json!({"id": id, "error": "truncated"})
    } else if text == "ENGINE" {
        json!({"id": id, "error": "engine", "detail": "out of memory"})
    } else {
        json!({"id": id, "text": text})
    }
}

/// A result frame with `items`.
fn result(out: &mut impl Write, id: &Value, items: &[Value]) {
    write_frame(out, &json!({"type": "result", "id": id, "items": items}));
}

#[allow(clippy::too_many_lines)] // one flat table of modes
fn fake_server(engine: &str, model: &Path) -> ExitCode {
    let mode = fs::read_to_string(model.join("fake-mode")).unwrap_or_else(|_| "echo".to_owned());
    let mode = mode.trim();
    let starts = fs::read_to_string(model.join("fake-log"))
        .unwrap_or_default()
        .lines()
        .filter(|l| l.starts_with(&format!("{engine} start")))
        .count();
    log(model, &format!("{engine} start {}", std::process::id()));
    let mut out = io::stdout().lock();
    let mut input = io::stdin().lock();
    if mode == "silent-exit" {
        return ExitCode::from(1);
    }
    let hash = match mode {
        "wrong-hash" => "fnv1a64:ffffffffffffffff".to_owned(),
        _ => model_hash(model).unwrap(),
    };
    // Loads its "model" for this many milliseconds before its hello, then
    // echoes (`slow-hello-800`).
    if let Some(ms) = mode
        .strip_prefix("slow-hello-")
        .and_then(|ms| ms.parse::<u64>().ok())
    {
        std::thread::sleep(Duration::from_millis(ms));
        log(model, &format!("{engine} loaded"));
    }
    let protocol = if mode == "bad-hello" { 99 } else { 1 };
    let limits = if mode == "small-limits" {
        json!({"max_items": 256, "max_item_bytes": 4, "max_request_bytes": 8})
    } else if mode.starts_with("max-items-100") {
        json!({"max_items": 100, "max_item_bytes": 67_108_864_u64,
               "max_request_bytes": 1_073_741_824_u64})
    } else {
        json!({"max_items": 256, "max_item_bytes": 67_108_864_u64,
               "max_request_bytes": 1_073_741_824_u64})
    };
    let mut hello = json!({
        "type": "hello", "protocol": protocol, "engine": engine,
        "model": {"dir": model.to_string_lossy(), "hash": hash},
        "limits": limits,
    });
    // A hello with no `options` list (mode `old-hello`) offers no optional
    // option; one that takes speculative decoding lists `spec` (mode `spec`);
    // any other mode lists `min_pixels` only.
    if mode == "spec" {
        hello["options"] = json!(["min_pixels", "spec"]);
    } else if mode != "old-hello" {
        hello["options"] = json!(["min_pixels"]);
    }
    write_frame(&mut out, &hello);
    match mode {
        // Answers as soon as it has the header, and never reads the images.
        "early-reply" => {
            if let Some(header) = read_header(&mut input) {
                log(model, &format!("{engine} early"));
                let items: Vec<Value> = ids_of(&header)
                    .iter()
                    .map(|i| json!({"id": i, "text": "early"}))
                    .collect();
                result(&mut out, &header["id"], &items);
            }
            std::thread::sleep(Duration::from_secs(600));
            return ExitCode::SUCCESS;
        }
        // Reads the whole request, writes the start of a reply frame, and
        // says no more.
        "partial-reply" => {
            if let Some((header, _, _)) = read_request(&mut input) {
                out.write_all(&1000u32.to_be_bytes()).unwrap();
                out.write_all(b"{\"type\":\"result\",\"id\":").unwrap();
                out.flush().unwrap();
                log(model, &format!("{engine} half-replied {}", header["id"]));
            }
            std::thread::sleep(Duration::from_secs(600));
            return ExitCode::SUCCESS;
        }
        // Reads the header and a little of the images, then stops reading.
        "stall-mid-payload" => {
            if read_header(&mut input).is_some() {
                let mut some = [0u8; 1000];
                let _ = input.read_exact(&mut some);
                log(model, &format!("{engine} stalled"));
            }
            std::thread::sleep(Duration::from_secs(600));
            return ExitCode::SUCCESS;
        }
        _ => {}
    }
    while let Some((header, raw, images)) = read_request(&mut input) {
        log(
            model,
            &format!(
                "{engine} request {} {}",
                images.len(),
                header.get("options").cloned().unwrap_or(json!({}))
            ),
        );
        // The header exactly as it came, and the image bytes as text.
        log(model, &format!("{engine} header {raw}"));
        log(
            model,
            &format!(
                "{engine} images {}",
                images
                    .iter()
                    .map(|i| String::from_utf8_lossy(i).replace('\n', "\\n"))
                    .collect::<Vec<_>>()
                    .join("|")
            ),
        );
        let id = header["id"].clone();
        let ids: Vec<Value> = header["items"]
            .as_array()
            .unwrap()
            .iter()
            .map(|i| i["id"].clone())
            .collect();
        // The first server dies on the request that holds a `CRASH` item
        // (any mode ending in `crash-on-marker`); a later one reads it.
        if mode.ends_with("crash-on-marker") && starts == 0 && images.iter().any(|i| i == b"CRASH")
        {
            return ExitCode::from(3);
        }
        match mode {
            "crash" => return ExitCode::from(3),
            "crash-once" if starts == 0 => return ExitCode::from(3),
            "hang" => {
                // A grandchild in the server's process group, which the
                // client's kill must reach too.
                let mut sleeper = std::process::Command::new(std::env::current_exe().unwrap())
                    .arg("--fake-sleeper")
                    .spawn()
                    .unwrap();
                log(
                    model,
                    &format!("{engine} pids {} {}", std::process::id(), sleeper.id()),
                );
                let _ = sleeper.wait();
            }
            "truncated-frame" => {
                out.write_all(&100u32.to_be_bytes()).unwrap();
                out.write_all(b"{\"type\":\"r").unwrap();
                out.flush().unwrap();
                return ExitCode::SUCCESS;
            }
            "oversize" => {
                out.write_all(&(200u32 << 20).to_be_bytes()).unwrap();
                out.flush().unwrap();
                std::thread::sleep(Duration::from_secs(600));
            }
            "not-json" => {
                out.write_all(&5u32.to_be_bytes()).unwrap();
                out.write_all(b"hello").unwrap();
                out.flush().unwrap();
            }
            "error-reply" => write_frame(
                &mut out,
                &json!({"type": "error", "id": id, "kind": "bad-request", "message": "no"}),
            ),
            "wrong-ids" => {
                let items: Vec<Value> = ids
                    .iter()
                    .zip(&images)
                    .map(|(i, image)| echo_item(&json!(i.as_u64().unwrap() + 1000), image))
                    .collect();
                result(&mut out, &id, &items);
            }
            "short" => {
                let items: Vec<Value> = ids
                    .iter()
                    .zip(&images)
                    .skip(1)
                    .map(|(i, image)| echo_item(i, image))
                    .collect();
                result(&mut out, &id, &items);
            }
            "huge-text" => {
                let items: Vec<Value> = ids
                    .iter()
                    .map(|i| json!({"id": i, "text": "x".repeat((1 << 20) + 1)}))
                    .collect();
                result(&mut out, &id, &items);
            }
            // Every reply twice: the second is a frame no request asked for.
            "double-reply" => {
                let items: Vec<Value> = ids
                    .iter()
                    .zip(&images)
                    .map(|(i, image)| echo_item(i, image))
                    .collect();
                result(&mut out, &id, &items);
                result(&mut out, &id, &items);
            }
            // Says its engine panicked, and then goes on serving as if
            // nothing happened (the client must not let it).
            "panic-linger" => {
                let items: Vec<Value> = ids
                    .iter()
                    .map(|i| json!({"id": i, "error": "engine", "detail": "engine panicked"}))
                    .collect();
                write_frame(
                    &mut out,
                    &json!({"type": "result", "id": id, "items": items, "exiting": true}),
                );
            }
            // Marks the GPU busy while it "reads": a second server that
            // finds the mark says so in the log.
            "gpu-probe" => {
                let mark = model.join("gpu-busy");
                if fs::OpenOptions::new()
                    .write(true)
                    .create_new(true)
                    .open(&mark)
                    .is_err()
                {
                    log(model, &format!("{engine} overlap"));
                }
                std::thread::sleep(Duration::from_millis(300));
                let _ = fs::remove_file(&mark);
                let items: Vec<Value> = ids
                    .iter()
                    .zip(&images)
                    .map(|(i, image)| echo_item(i, image))
                    .collect();
                result(&mut out, &id, &items);
            }
            // Echoes, and writes its timings on stderr as the real servers
            // do, after a line with words from a page that must never be
            // forwarded.
            "echo-timed" => {
                let n = images.len();
                let mut err = io::stderr().lock();
                let _ = writeln!(err, "{engine}-serve: Quillwort from the page");
                if engine == "paddle" {
                    let _ = writeln!(
                        err,
                        "paddle-serve: timings: {n} crops, 1 batches, {} patches, 9 steps, \
                         40 tokens, 0 regrows; preprocess 0.010, vision 0.020 (wait 0.030), \
                         prefill 0.040, decode 0.050, wall 0.200 s",
                        n * 100
                    );
                } else {
                    let _ = writeln!(
                        err,
                        "ovis-serve: timings: {n} pages, {n} rows, 9 steps, 40 tokens; prep \
                         0.010 (wait 0.001), vision 0.020, embed 0.002, prefill 0.040, decode \
                         0.050 gpu / 0.060 wall, detok 0.001, total 0.200 s"
                    );
                }
                let _ = writeln!(
                    err,
                    "{engine}-serve: request {id}: {n} items, {n} ok, 0 failed, 0.20 s"
                );
                drop(err);
                let items: Vec<Value> = ids
                    .iter()
                    .zip(&images)
                    .map(|(i, image)| echo_item(i, image))
                    .collect();
                result(&mut out, &id, &items);
            }
            _ => {
                let items: Vec<Value> = ids
                    .iter()
                    .zip(&images)
                    .map(|(i, image)| echo_item(i, image))
                    .collect();
                result(&mut out, &id, &items);
            }
        }
    }
    ExitCode::SUCCESS
}

// ---- fixtures --------------------------------------------------------------

static SERIAL: AtomicUsize = AtomicUsize::new(0);

/// A private directory with an engine directory (`paddle-serve` and
/// `ovis-serve`, symlinks to this binary) and a fake model directory (a
/// `config.json` and a `model.safetensors` header).
struct Fixture {
    root: PathBuf,
    engines: PathBuf,
    model: PathBuf,
}

impl Fixture {
    fn new(mode: &str) -> Self {
        let root = std::env::temp_dir().join(format!(
            "scand-engine-test-{}-{}",
            std::process::id(),
            SERIAL.fetch_add(1, Ordering::SeqCst)
        ));
        let _ = fs::remove_dir_all(&root);
        let engines = root.join("engines");
        let model = root.join("model");
        fs::create_dir_all(&engines).unwrap();
        fs::create_dir_all(&model).unwrap();
        let exe = std::env::current_exe().unwrap();
        for name in ["paddle-serve", "ovis-serve"] {
            std::os::unix::fs::symlink(&exe, engines.join(name)).unwrap();
        }
        fs::write(model.join("config.json"), b"{\"fake\": true}").unwrap();
        fs::write(model.join("preprocessor_config.json"), b"{}").unwrap();
        fs::write(model.join("tokenizer.json"), b"{}").unwrap();
        let mut weights = 2u64.to_le_bytes().to_vec();
        weights.extend_from_slice(b"{}weights");
        fs::write(model.join("model.safetensors"), weights).unwrap();
        fs::write(model.join("fake-mode"), mode).unwrap();
        Self {
            root,
            engines,
            model: model.canonicalize().unwrap(),
        }
    }

    fn set_mode(&self, mode: &str) {
        fs::write(self.model.join("fake-mode"), mode).unwrap();
    }

    fn reader(&self, kind: EngineKind) -> EngineReader {
        EngineReader::new(
            kind,
            self.engines.join(kind.program()),
            vec![OsString::from("--model-dir"), self.model.clone().into()],
        )
        .with_expected_hash(model_hash(&self.model).unwrap())
        .with_timeout(Duration::from_secs(10))
        .with_startup_timeout(Duration::from_secs(10))
    }

    fn log(&self) -> Vec<String> {
        fs::read_to_string(self.model.join("fake-log"))
            .unwrap_or_default()
            .lines()
            .map(str::to_owned)
            .collect()
    }

    fn count(&self, prefix: &str) -> usize {
        self.log().iter().filter(|l| l.starts_with(prefix)).count()
    }

    fn options(&self) -> EngineOptions {
        EngineOptions {
            dir: Some(self.engines.clone()),
            ..EngineOptions::default()
        }
    }

    fn spec(&self, kind: &str) -> String {
        format!("engine:{kind}#{}", self.model.display())
    }
}

impl Drop for Fixture {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.root);
    }
}

fn items<'a>(images: &'a [&'a [u8]]) -> Vec<BatchItem<'a>> {
    images
        .iter()
        .map(|image| BatchItem {
            image,
            media_type: "image/png",
            dpi: 300.0,
            hint: None,
        })
        .collect()
}

fn ok(texts: &[&str]) -> Vec<Result<String, ReadError>> {
    texts.iter().map(|t| Ok((*t).to_owned())).collect()
}

fn alive(pid: u32) -> bool {
    let pid = rustix::process::Pid::from_raw(i32::try_from(pid).unwrap()).unwrap();
    rustix::process::test_kill_process(pid).is_ok()
}

/// Wait up to three seconds for `pid` to be gone.
fn gone(pid: u32) -> bool {
    let until = Instant::now() + Duration::from_secs(3);
    while Instant::now() < until {
        if !alive(pid) {
            return true;
        }
        std::thread::sleep(Duration::from_millis(20));
    }
    false
}

fn pids(fixture: &Fixture, what: &str) -> Vec<u32> {
    fixture
        .log()
        .iter()
        .filter_map(|l| l.strip_prefix(what))
        .flat_map(|rest| {
            rest.split_whitespace()
                .map(|p| p.parse::<u32>().unwrap())
                .collect::<Vec<_>>()
        })
        .collect()
}

// ---- the server's life -----------------------------------------------------

fn happy_path_one_process_many_batches() {
    let f = Fixture::new("echo");
    let reader = f.reader(EngineKind::Paddle);
    assert_eq!(reader.name(), "engine:paddle");
    assert_eq!(reader.scope(), Scope::Block);
    assert_eq!(reader.batch_limit(), Some(48));
    let first = reader.read_batch(&items(&[b"alpha", b"beta", b"gamma"]));
    assert_eq!(first, ok(&["alpha", "beta", "gamma"]));
    let second = reader.read_batch(&items(&[b"delta"]));
    assert_eq!(second, ok(&["delta"]));
    // One server process, two requests: the model is loaded once.
    assert_eq!(f.count("paddle start"), 1);
    let requests: Vec<String> = f
        .log()
        .into_iter()
        .filter(|l| l.starts_with("paddle request"))
        .collect();
    assert_eq!(requests.len(), 2);
    assert!(requests[0].starts_with("paddle request 3 "), "{requests:?}");
    // 300 dpi capped at 200 dpi.
    let scaled = requests[0].contains("\"pixel_scale\":0.666");
    assert!(scaled, "{requests:?}");
    // Per-item reads go through the same server as a batch of one.
    assert_eq!(reader.read(b"one", "image/png"), Ok("one".to_owned()));
    assert_eq!(f.count("paddle start"), 1);
}

fn options_follow_the_resolution_settings() {
    let f = Fixture::new("echo");
    let paddle = f.reader(EngineKind::Paddle).with_paddle_max_dpi(300);
    let at = |dpi: f64| BatchItem {
        image: b"x",
        media_type: "image/png",
        dpi,
        hint: None,
    };
    // At or under the cap: no scale. Over it: the cap's share, never above 1.
    assert_eq!(paddle.read_batch(&[at(300.0)]).len(), 1);
    assert_eq!(paddle.read_batch(&[at(600.0)]).len(), 1);
    assert_eq!(paddle.read_batch(&[at(200.0)]).len(), 1);
    let ovis = f.reader(EngineKind::Ovis).with_ovis_max_pixels(2_359_296);
    assert_eq!(ovis.read_batch(&[at(300.0)]).len(), 1);
    let log = f.log();
    let options: Vec<&str> = log
        .iter()
        .filter(|l| l.contains(" request "))
        .map(|l| l.splitn(4, ' ').nth(3).unwrap())
        .collect();
    let expected = [
        "{}",
        "{\"pixel_scale\":0.5}",
        "{}",
        "{\"max_pixels\":2359296}",
    ];
    assert_eq!(options, expected);
}

fn per_item_errors_cost_only_their_items() {
    let f = Fixture::new("echo");
    let reader = f.reader(EngineKind::Paddle);
    let results = reader.read_batch(&items(&[b"ERR:not a PNG", b"TRUNC", b"ENGINE", b"fine"]));
    let kinds: Vec<&str> = results
        .iter()
        .map(|r| match r {
            Ok(_) => "text",
            Err(ReadError::Engine(_)) => "engine",
            Err(ReadError::Truncated(_)) => "truncated",
            Err(_) => "other",
        })
        .collect();
    let expected = ["engine", "truncated", "engine", "text"];
    assert_eq!(kinds, expected, "{results:?}");
    assert_eq!(results[3], Ok("fine".to_owned()));
    // The detail is only in the revealed form.
    let Err(error) = &results[0] else {
        unreachable!()
    };
    assert!(!error.to_string().contains("not a PNG"), "{error}");
    assert!(error.reveal().to_string().contains("not a PNG"));
    // The server lives on.
    assert_eq!(reader.read_batch(&items(&[b"again"])), ok(&["again"]));
    assert_eq!(f.count("paddle start"), 1);
}

/// A reply that breaks the protocol fails every item of its batch, and the
/// server is replaced for the next batch.
fn broken_reply(mode: &str, check: fn(&ReadError) -> bool) {
    let f = Fixture::new(mode);
    let reader = f.reader(EngineKind::Ovis);
    let started = Instant::now();
    let results = reader.read_batch(&items(&[b"a", b"b"]));
    assert!(started.elapsed() < Duration::from_secs(5), "{mode}: slow");
    assert_eq!(results.len(), 2);
    for r in &results {
        assert!(r.as_ref().is_err_and(check), "{mode}: {r:?}");
    }
    let first = pids(&f, "ovis start ");
    assert_eq!(first.len(), 1);
    assert!(gone(first[0]), "{mode}: the broken server still runs");
    f.set_mode("echo");
    assert_eq!(reader.read_batch(&items(&[b"c"])), ok(&["c"]));
    assert_eq!(f.count("ovis start"), 2, "{mode}");
}

fn wrong_ids() {
    broken_reply("wrong-ids", |e| matches!(e, ReadError::Malformed(_)));
}

fn too_few_items() {
    broken_reply("short", |e| matches!(e, ReadError::Malformed(_)));
}

fn truncated_frame() {
    broken_reply("truncated-frame", |e| matches!(e, ReadError::Malformed(_)));
}

fn not_json() {
    broken_reply("not-json", |e| matches!(e, ReadError::Malformed(_)));
}

fn oversize_reply() {
    broken_reply("oversize", |e| matches!(e, ReadError::TooLarge(_)));
}

fn error_reply() {
    broken_reply("error-reply", |e| matches!(e, ReadError::Protocol(_)));
}

fn a_reading_over_a_mebibyte_is_a_failed_item() {
    let f = Fixture::new("huge-text");
    let reader = f.reader(EngineKind::Ovis);
    let results = reader.read_batch(&items(&[b"a"]));
    let too_large = matches!(results[0], Err(ReadError::TooLarge(_)));
    assert!(too_large, "{results:?}");
}

fn a_hung_server_is_killed_with_its_group_at_the_deadline() {
    let f = Fixture::new("hang");
    let reader = f
        .reader(EngineKind::Paddle)
        .with_timeout(Duration::from_millis(400))
        .with_per_item(Duration::ZERO);
    let started = Instant::now();
    let results = reader.read_batch(&items(&[b"a"]));
    let took = started.elapsed();
    let timed_out = matches!(results[0], Err(ReadError::Timeout(_)));
    assert!(timed_out, "{results:?}");
    assert!(took < Duration::from_secs(3), "{took:?}");
    let both = pids(&f, "paddle pids ");
    assert_eq!(both.len(), 2, "{:?}", f.log());
    for pid in both {
        assert!(gone(pid), "process {pid} survived the deadline");
    }
}

fn the_deadline_grows_with_the_batch() {
    let reader = EngineReader::new(EngineKind::Paddle, "/nonexistent", Vec::new())
        .with_timeout(Duration::from_secs(10))
        .with_per_item(Duration::from_secs(2));
    assert_eq!(reader.batch_deadline(1), Duration::from_secs(12));
    assert_eq!(reader.batch_deadline(48), Duration::from_secs(106));
}

fn a_crashing_server_is_restarted_at_most_once_per_document() {
    let f = Fixture::new("crash");
    let reader = f.reader(EngineKind::Paddle);
    reader.begin_document();
    for _ in 0..3 {
        let results = reader.read_batch(&items(&[b"a"]));
        assert!(results[0].is_err(), "{results:?}");
    }
    // The first start, one restart, and then no more for this document.
    assert_eq!(f.count("paddle start"), 2, "{:?}", f.log());
    assert_eq!(f.count("paddle request"), 2);
    // A new document may start it again.
    f.set_mode("echo");
    reader.begin_document();
    assert_eq!(reader.read_batch(&items(&[b"b"])), ok(&["b"]));
    assert_eq!(f.count("paddle start"), 3);
}

fn a_server_that_crashes_once_serves_the_rest_of_the_document() {
    let f = Fixture::new("crash-once");
    let reader = f.reader(EngineKind::Ovis);
    reader.begin_document();
    let first = reader.read_batch(&items(&[b"a", b"b"]));
    let stopped = |r: &Result<String, ReadError>| matches!(r, Err(ReadError::Protocol(_)));
    assert!(first.iter().all(stopped), "{first:?}");
    assert_eq!(reader.read_batch(&items(&[b"c"])), ok(&["c"]));
    assert_eq!(reader.read_batch(&items(&[b"d"])), ok(&["d"]));
    assert_eq!(f.count("ovis start"), 2);
}

fn a_server_that_cannot_start_fails_the_batch_with_a_start_error() {
    for (mode, word) in [
        ("silent-exit", "hello"),
        ("bad-hello", "protocol"),
        ("wrong-hash", "model"),
    ] {
        let f = Fixture::new(mode);
        let reader = f.reader(EngineKind::Paddle);
        let results = reader.read_batch(&items(&[b"a"]));
        let Err(error) = &results[0] else {
            panic!("{mode}: {results:?}")
        };
        assert!(matches!(error, ReadError::Spawn(_)), "{mode}: {error:?}");
        let revealed = error.reveal().to_string();
        assert!(revealed.contains(word), "{mode}: {revealed}");
    }
}

fn dropping_the_reader_ends_its_server() {
    let f = Fixture::new("echo");
    let reader = f.reader(EngineKind::Paddle);
    assert_eq!(reader.read_batch(&items(&[b"a"])), ok(&["a"]));
    let pid = pids(&f, "paddle start ")[0];
    assert!(alive(pid));
    drop(reader);
    assert!(gone(pid), "the server outlived its reader");
}

// ---- warming up ahead of the pages -------------------------------------------

fn a_warm_up_starts_the_server_and_the_first_batch_uses_it() {
    let f = Fixture::new("echo");
    let reader = f.reader(EngineKind::Ovis);
    assert_eq!(reader.warm_up(None), Ok(true));
    assert_eq!(f.count("ovis start"), 1);
    assert_eq!(f.count("ovis request"), 0, "a warm-up sends no request");
    // A second warm-up finds the server running.
    assert_eq!(reader.warm_up(None), Ok(false));
    reader.begin_document();
    assert_eq!(reader.read_batch(&items(&[b"a", b"b"])), ok(&["a", "b"]));
    assert_eq!(f.count("ovis start"), 1, "{:?}", f.log());
}

fn a_batch_that_comes_while_the_server_loads_waits_for_it() {
    let f = Fixture::new("slow-hello-800");
    let reader = f.reader(EngineKind::Paddle);
    std::thread::scope(|scope| {
        let warm = scope.spawn(|| reader.warm_up(None));
        // The batch arrives while the warm-up's server is still loading.
        let until = Instant::now() + Duration::from_secs(5);
        while f.count("paddle start") == 0 {
            assert!(Instant::now() < until, "the warm-up never started a server");
            std::thread::sleep(Duration::from_millis(5));
        }
        assert_eq!(f.count("paddle loaded"), 0);
        reader.begin_document();
        assert_eq!(reader.read_batch(&items(&[b"a"])), ok(&["a"]));
        assert_eq!(warm.join().unwrap(), Ok(true));
    });
    // One server: the batch waited for the one that was loading.
    assert_eq!(f.count("paddle start"), 1, "{:?}", f.log());
}

fn the_two_engines_load_at_the_same_time() {
    let f = Fixture::new("slow-hello-700");
    let paddle = f.reader(EngineKind::Paddle);
    let ovis = f.reader(EngineKind::Ovis);
    let started = Instant::now();
    std::thread::scope(|scope| {
        let a = scope.spawn(|| paddle.warm_up(None));
        let b = scope.spawn(|| ovis.warm_up(None));
        assert_eq!(a.join().unwrap(), Ok(true));
        assert_eq!(b.join().unwrap(), Ok(true));
    });
    // Not one after the other (that would take 1.4 s and more).
    let took = started.elapsed();
    assert!(took < Duration::from_millis(1300), "{took:?}");
}

fn a_failed_warm_up_costs_the_document_nothing() {
    let f = Fixture::new("silent-exit");
    let reader = f.reader(EngineKind::Paddle);
    let Err(error) = reader.warm_up(None) else {
        panic!("a server that exits before its hello warmed up")
    };
    assert!(matches!(error, ReadError::Spawn(_)), "{error:?}");
    // The first batch of the document starts a server again.
    f.set_mode("echo");
    reader.begin_document();
    assert_eq!(reader.read_batch(&items(&[b"a"])), ok(&["a"]));
    assert_eq!(f.count("paddle start"), 2, "{:?}", f.log());
}

fn a_stop_gives_up_a_warm_up_and_kills_the_loading_server() {
    let f = Fixture::new("slow-hello-5000");
    let reader = f.reader(EngineKind::Ovis);
    let stop = std::sync::atomic::AtomicBool::new(false);
    let started = Instant::now();
    std::thread::scope(|scope| {
        let warm = scope.spawn(|| reader.warm_up(Some(&stop)));
        let until = Instant::now() + Duration::from_secs(5);
        while f.count("ovis start") == 0 {
            assert!(Instant::now() < until, "the warm-up never started a server");
            std::thread::sleep(Duration::from_millis(5));
        }
        stop.store(true, Ordering::SeqCst);
        assert_eq!(warm.join().unwrap(), Err(ReadError::Stopped));
    });
    assert!(started.elapsed() < Duration::from_secs(3));
    let pid = pids(&f, "ovis start ")[0];
    assert!(gone(pid), "the loading server outlived the stop");
}

/// An image larger than any pipe buffer, so that writing it blocks until the
/// server reads.
fn big_image() -> Vec<u8> {
    vec![b'x'; 4 << 20]
}

fn a_server_that_answers_before_it_has_the_request_fails_the_batch_at_once() {
    let f = Fixture::new("early-reply");
    let reader = f
        .reader(EngineKind::Paddle)
        .with_timeout(Duration::from_secs(30));
    let big = big_image();
    let started = Instant::now();
    let results = reader.read_batch(&items(&[&big, b"b"]));
    let took = started.elapsed();
    // Well before the 30 s deadline: the early frame fails the batch.
    assert!(took < Duration::from_secs(5), "{took:?}");
    for r in &results {
        assert!(matches!(r, Err(ReadError::Malformed(_))), "{r:?}");
    }
    assert_eq!(f.count("paddle early"), 1, "{:?}", f.log());
    let first = pids(&f, "paddle start ");
    assert!(gone(first[0]), "the server still runs");
}

fn a_server_that_stops_reading_mid_request_is_killed_at_the_deadline() {
    let f = Fixture::new("stall-mid-payload");
    let reader = f
        .reader(EngineKind::Paddle)
        .with_timeout(Duration::from_millis(500))
        .with_per_item(Duration::ZERO);
    let big = big_image();
    let started = Instant::now();
    let results = reader.read_batch(&items(&[&big]));
    let took = started.elapsed();
    assert!(
        matches!(results[0], Err(ReadError::Timeout(_))),
        "{results:?}"
    );
    // The deadline covers the write: it is not waited out twice, and the
    // kill does not wait for a writer that is stuck.
    assert!(took < Duration::from_secs(3), "{took:?}");
    assert_eq!(f.count("paddle stalled"), 1, "{:?}", f.log());
    let first = pids(&f, "paddle start ");
    assert!(gone(first[0]), "the server still runs");
}

fn a_frame_no_request_asked_for_breaks_the_protocol() {
    let f = Fixture::new("double-reply");
    let reader = f.reader(EngineKind::Ovis);
    reader.begin_document();
    assert_eq!(reader.read_batch(&items(&[b"a"])), ok(&["a"]));
    // Make sure the second frame has arrived before the next batch.
    std::thread::sleep(Duration::from_millis(200));
    let results = reader.read_batch(&items(&[b"b"]));
    let unasked = matches!(&results[0], Err(e @ ReadError::Malformed(_)) if e.reveal().to_string().contains("no request asked for"));
    assert!(unasked, "{results:?}");
    let first = pids(&f, "ovis start ");
    assert!(gone(first[0]), "the server still runs");
    f.set_mode("echo");
    assert_eq!(reader.read_batch(&items(&[b"c"])), ok(&["c"]));
    assert_eq!(f.count("ovis start"), 2);
}

fn a_server_whose_engine_panicked_is_never_used_again() {
    let f = Fixture::new("panic-linger");
    let reader = f.reader(EngineKind::Paddle);
    reader.begin_document();
    let results = reader.read_batch(&items(&[b"a", b"b"]));
    for r in &results {
        assert!(
            matches!(r, Err(ReadError::Engine(m)) if m.contains("panicked")),
            "{r:?}"
        );
    }
    // The server said it is exiting; even though it did not, it is killed,
    // and the next batch starts a new one (the document's one restart).
    let first = pids(&f, "paddle start ");
    assert!(gone(first[0]), "the server still runs");
    let again = reader.read_batch(&items(&[b"c"]));
    assert!(matches!(again[0], Err(ReadError::Engine(_))), "{again:?}");
    assert_eq!(f.count("paddle start"), 2);
    // Each counted as a failed server: no third start in this document.
    let refused = reader.read_batch(&items(&[b"d"]));
    assert!(
        matches!(refused[0], Err(ReadError::Spawn(_))),
        "{refused:?}"
    );
    assert_eq!(f.count("paddle start"), 2);
    assert_eq!(f.count("paddle request"), 2);
    // The next document starts afresh.
    f.set_mode("echo");
    reader.begin_document();
    assert_eq!(reader.read_batch(&items(&[b"e"])), ok(&["e"]));
}

fn the_servers_limits_are_kept() {
    let f = Fixture::new("small-limits");
    let reader = f.reader(EngineKind::Paddle);
    let results = reader.read_batch(&items(&[b"aaaaa", b"bbb", b"ccc", b"ddd"]));
    // Over the 4-byte item limit: fails alone, never sent.
    assert!(
        matches!(results[0], Err(ReadError::Image(_))),
        "{results:?}"
    );
    assert_eq!(&results[1..], ok(&["bbb", "ccc", "ddd"]));
    // At most 8 bytes per request: 3 + 3, then 3.
    let sizes: Vec<String> = f
        .log()
        .iter()
        .filter_map(|l| l.strip_prefix("paddle request "))
        .map(|rest| rest.split(' ').next().unwrap().to_owned())
        .collect();
    assert_eq!(sizes, ["2", "1"]);
    assert_eq!(f.count("paddle start"), 1);
}

/// The sizes of the requests the fake server got, in order.
fn request_sizes(f: &Fixture, engine: &str) -> Vec<usize> {
    f.log()
        .iter()
        .filter_map(|l| l.strip_prefix(&format!("{engine} request ")))
        .map(|rest| rest.split(' ').next().unwrap().parse().unwrap())
        .collect()
}

fn a_paddle_request_holds_one_batch_unless_larger_requests_are_opted_in() {
    let f = Fixture::new("echo");
    // By default a request is one batch: 48 crops, 64 pages.
    let reader = f.reader(EngineKind::Paddle);
    assert_eq!(reader.batch_limit(), Some(48));
    assert_eq!(reader.request_limit(), Some(48));
    assert_eq!(f.reader(EngineKind::Ovis).request_limit(), Some(64));
    let texts: Vec<String> = (0..100).map(|n| format!("crop {n}")).collect();
    let images: Vec<&[u8]> = texts.iter().map(String::as_bytes).collect();
    let expected: Vec<&str> = texts.iter().map(String::as_str).collect();
    assert_eq!(reader.read_batch(&items(&images)), ok(&expected));
    assert_eq!(request_sizes(&f, "paddle"), [48, 48, 4]);
    // `paddle_request_items` as a spec gives it: the default, then 256.
    let spec = |request_items: u32| {
        let options = EngineOptions {
            paddle_request_items: request_items,
            ..f.options()
        };
        let spec = parse_spec(&f.spec("paddle"), &options).unwrap();
        let reader = spec.build();
        (reader.batch_limit(), reader.request_limit())
    };
    assert_eq!(spec(48), (Some(48), Some(48)));
    assert_eq!(spec(256), (Some(48), Some(256)));

    // Opted in: requests of up to 256 (the protocol's limit).
    let f = Fixture::new("echo");
    let reader = f.reader(EngineKind::Paddle).with_request_limit(256);
    assert_eq!(reader.request_limit(), Some(256));
    let texts: Vec<String> = (0..300).map(|n| format!("crop {n}")).collect();
    let images: Vec<&[u8]> = texts.iter().map(String::as_bytes).collect();
    let results = reader.read_batch(&items(&images));
    let expected: Vec<&str> = texts.iter().map(String::as_str).collect();
    assert_eq!(results, ok(&expected));
    assert_eq!(request_sizes(&f, "paddle"), [256, 44]);
    // Each request's deadline is the timeout plus 5 s for each of its items.
    let reader = reader.with_per_item(Duration::from_secs(5));
    assert_eq!(
        reader.batch_deadline(256),
        Duration::from_secs(10 + 5 * 256)
    );
    assert_eq!(f.count("paddle start"), 1);
}

fn a_server_that_takes_fewer_items_gets_requests_of_its_own_limit() {
    let f = Fixture::new("max-items-100");
    let reader = f.reader(EngineKind::Paddle).with_request_limit(256);
    let texts: Vec<String> = (0..150).map(|n| format!("crop {n}")).collect();
    let images: Vec<&[u8]> = texts.iter().map(String::as_bytes).collect();
    let results = reader.read_batch(&items(&images));
    assert!(results.iter().all(Result::is_ok), "{results:?}");
    assert_eq!(request_sizes(&f, "paddle"), [100, 50]);
}

fn a_failed_item_of_a_large_request_costs_only_itself() {
    let f = Fixture::new("echo");
    let reader = f.reader(EngineKind::Paddle).with_request_limit(256);
    let texts: Vec<String> = (0..200)
        .map(|n| match n {
            77 => "ERR:not a PNG".to_owned(),
            150 => "TRUNC".to_owned(),
            _ => format!("crop {n}"),
        })
        .collect();
    let images: Vec<&[u8]> = texts.iter().map(String::as_bytes).collect();
    let results = reader.read_batch(&items(&images));
    assert_eq!(request_sizes(&f, "paddle"), [200]);
    for (n, result) in results.iter().enumerate() {
        match n {
            77 => assert!(matches!(result, Err(ReadError::Engine(_))), "{result:?}"),
            150 => assert!(matches!(result, Err(ReadError::Truncated(_))), "{result:?}"),
            _ => assert_eq!(result.as_deref(), Ok(texts[n].as_str())),
        }
    }
}

/// 144 crops (three batches of 48) with `CRASH` as crop 48, the first of
/// the second batch.
fn three_batches_with_a_crash() -> Vec<String> {
    (0..144)
        .map(|n| {
            if n == 48 {
                "CRASH".to_owned()
            } else {
                format!("crop {n}")
            }
        })
        .collect()
}

/// The crops of `results` that failed, by position.
fn failed(results: &[Result<String, ReadError>]) -> Vec<usize> {
    results
        .iter()
        .enumerate()
        .filter(|(_, r)| r.is_err())
        .map(|(n, _)| n)
        .collect()
}

fn a_server_crash_loses_the_crops_of_its_request_and_joining_makes_that_request_larger() {
    let texts = three_batches_with_a_crash();
    let images: Vec<&[u8]> = texts.iter().map(String::as_bytes).collect();
    let lost = |results: &[Result<String, ReadError>], range: std::ops::Range<usize>| {
        assert_eq!(failed(results), range.clone().collect::<Vec<_>>());
        for n in range {
            assert!(
                matches!(results[n], Err(ReadError::Protocol(_))),
                "{:?}",
                results[n]
            );
        }
    };

    // The default: the lane hands the reader one batch per call, and each
    // is one request. The crash costs the second batch only; the restarted
    // server reads the third.
    let f = Fixture::new("crash-on-marker");
    let reader = f.reader(EngineKind::Paddle);
    let mut results = Vec::new();
    for batch in images.chunks(48) {
        results.extend(reader.read_batch(&items(batch)));
    }
    lost(&results, 48..96);
    assert_eq!(results[0].as_deref(), Ok("crop 0"));
    assert_eq!(results[143].as_deref(), Ok("crop 143"));
    assert_eq!(request_sizes(&f, "paddle"), [48, 48, 48]);
    assert_eq!(f.count("paddle start"), 2);

    // Joining opted in: the lane hands the three batches as one call, which
    // is one request, and the crash costs all 144 crops.
    let f = Fixture::new("crash-on-marker");
    let reader = f.reader(EngineKind::Paddle).with_request_limit(256);
    let results = reader.read_batch(&items(&images));
    lost(&results, 0..144);
    assert_eq!(request_sizes(&f, "paddle"), [144]);
    // The restarted server reads the next call of the document.
    let results = reader.read_batch(&items(&images));
    assert!(failed(&results).is_empty(), "{results:?}");
    assert_eq!(f.count("paddle start"), 2);
    // And so does the next document.
    reader.begin_document();
    let results = reader.read_batch(&items(&images));
    assert!(failed(&results).is_empty(), "{results:?}");
    assert_eq!(request_sizes(&f, "paddle"), [144, 144, 144]);

    // A server that takes at most 100 items: the joined call goes as
    // requests of 100 and 44; the crash costs the first 100, and the
    // restarted server reads the last 44.
    let f = Fixture::new("max-items-100-crash-on-marker");
    let reader = f.reader(EngineKind::Paddle).with_request_limit(256);
    let results = reader.read_batch(&items(&images));
    lost(&results, 0..100);
    assert_eq!(results[100].as_deref(), Ok("crop 100"));
    assert_eq!(request_sizes(&f, "paddle"), [100, 44]);
    assert_eq!(f.count("paddle start"), 2);
    reader.begin_document();
    let results = reader.read_batch(&items(&images));
    assert!(failed(&results).is_empty(), "{results:?}");
}

fn a_stop_gives_up_the_request_in_flight_and_kills_its_server() {
    let f = Fixture::new("hang");
    let reader = f
        .reader(EngineKind::Paddle)
        .with_timeout(Duration::from_secs(60));
    let stop = std::sync::atomic::AtomicBool::new(false);
    std::thread::scope(|scope| {
        let job = scope.spawn(|| reader.read_batch_until(&items(&[b"a", b"b"]), Some(&stop)));
        let until = Instant::now() + Duration::from_secs(10);
        while pids(&f, "paddle pids ").len() < 2 {
            assert!(Instant::now() < until, "the request never started");
            std::thread::sleep(Duration::from_millis(20));
        }
        let stopped_at = Instant::now();
        stop.store(true, Ordering::SeqCst);
        let results = job.join().unwrap();
        let took = stopped_at.elapsed();
        assert!(
            results.iter().all(|r| matches!(r, Err(ReadError::Stopped))),
            "{results:?}"
        );
        assert!(took < Duration::from_secs(2), "{took:?}");
    });
    for pid in pids(&f, "paddle pids ") {
        assert!(gone(pid), "process {pid} outlived the stop");
    }
    // No request starts once the flag is set.
    f.set_mode("echo");
    let results = reader.read_batch_until(&items(&[b"c"]), Some(&stop));
    assert!(matches!(results[0], Err(ReadError::Stopped)), "{results:?}");
    assert_eq!(f.count("paddle start"), 1);
}

/// Run `reader` on `images` under a stop flag set once the fake server's
/// log has a line starting with `ready`; returns the results and how long
/// the call took after the stop.
fn stopped_once(
    f: &Fixture,
    reader: &EngineReader,
    images: &[&[u8]],
    ready: &str,
) -> (Vec<Result<String, ReadError>>, Duration) {
    let stop = std::sync::atomic::AtomicBool::new(false);
    std::thread::scope(|scope| {
        let job = scope.spawn(|| reader.read_batch_until(&items(images), Some(&stop)));
        let until = Instant::now() + Duration::from_secs(10);
        while f.count(ready) == 0 {
            assert!(Instant::now() < until, "never {ready}: {:?}", f.log());
            std::thread::sleep(Duration::from_millis(20));
        }
        let stopped_at = Instant::now();
        stop.store(true, Ordering::SeqCst);
        let results = job.join().unwrap();
        (results, stopped_at.elapsed())
    })
}

/// After a stop killed `reader`'s server, the document still has its one
/// restart: two crashing servers start before the third request is refused
/// (a stop counted as a failure would leave room for one).
fn the_stop_used_no_restart(f: &Fixture, reader: &EngineReader, kind: &str) {
    let starts = f.count(&format!("{kind} start"));
    f.set_mode("crash");
    for _ in 0..2 {
        let results = reader.read_batch(&items(&[b"a"]));
        assert!(
            matches!(results[0], Err(ReadError::Protocol(_))),
            "{results:?}"
        );
    }
    let results = reader.read_batch(&items(&[b"a"]));
    assert!(
        matches!(results[0], Err(ReadError::Spawn(_))),
        "{results:?}"
    );
    assert_eq!(f.count(&format!("{kind} start")), starts + 2);
}

fn a_stop_during_a_partial_write_gives_up_the_request_without_using_the_restart() {
    let f = Fixture::new("stall-mid-payload");
    let reader = f
        .reader(EngineKind::Paddle)
        .with_timeout(Duration::from_secs(60));
    let big = big_image();
    let (results, took) = stopped_once(&f, &reader, &[&big], "paddle stalled");
    assert!(matches!(results[0], Err(ReadError::Stopped)), "{results:?}");
    assert!(took < Duration::from_secs(2), "{took:?}");
    let first = pids(&f, "paddle start ");
    assert!(gone(first[0]), "the server still runs");
    the_stop_used_no_restart(&f, &reader, "paddle");
}

fn a_stop_during_a_partial_reply_gives_up_the_request_without_using_the_restart() {
    let f = Fixture::new("partial-reply");
    let reader = f
        .reader(EngineKind::Paddle)
        .with_timeout(Duration::from_secs(60));
    let (results, took) = stopped_once(&f, &reader, &[b"a", b"b"], "paddle half-replied");
    assert!(
        results.iter().all(|r| matches!(r, Err(ReadError::Stopped))),
        "{results:?}"
    );
    assert!(took < Duration::from_secs(2), "{took:?}");
    let first = pids(&f, "paddle start ");
    assert!(gone(first[0]), "the server still runs");
    the_stop_used_no_restart(&f, &reader, "paddle");
}

fn a_stop_while_waiting_for_the_gpu_fails_the_items_without_a_request() {
    // One reader holds the GPU in a request that hangs.
    let busy = Fixture::new("hang");
    let holder = busy
        .reader(EngineKind::Paddle)
        .with_timeout(Duration::from_secs(60));
    let waiting = Fixture::new("echo");
    let other = waiting.reader(EngineKind::Ovis);
    let held = std::sync::atomic::AtomicBool::new(false);
    let stop = std::sync::atomic::AtomicBool::new(false);
    std::thread::scope(|scope| {
        let holding = scope.spawn(|| holder.read_batch_until(&items(&[b"a"]), Some(&held)));
        let until = Instant::now() + Duration::from_secs(10);
        while pids(&busy, "paddle pids ").len() < 2 {
            assert!(Instant::now() < until, "the request never started");
            std::thread::sleep(Duration::from_millis(20));
        }
        // The other document's reader waits for the GPU; its stop ends the
        // wait at once, and it starts no server and sends nothing.
        let job = scope.spawn(|| other.read_batch_until(&items(&[b"x", b"y"]), Some(&stop)));
        std::thread::sleep(Duration::from_millis(200));
        assert!(!job.is_finished(), "it did not wait for the GPU");
        let stopped_at = Instant::now();
        stop.store(true, Ordering::SeqCst);
        let results = job.join().unwrap();
        let took = stopped_at.elapsed();
        held.store(true, Ordering::SeqCst);
        let _ = holding.join().unwrap();
        assert!(
            results.iter().all(|r| matches!(r, Err(ReadError::Stopped))),
            "{results:?}"
        );
        assert!(took < Duration::from_secs(1), "{took:?}");
    });
    assert_eq!(waiting.count("ovis start"), 0);
    // Without a stop it reads normally once the GPU is free.
    assert_eq!(other.read_batch(&items(&[b"x"])), ok(&["x"]));
}

fn two_documents_at_once_never_share_the_gpu() {
    let f = Fixture::new("gpu-probe");
    let a = f.reader(EngineKind::Paddle);
    let b = f.reader(EngineKind::Ovis);
    // Start both servers first, so that the two batches meet at the lock.
    assert_eq!(a.read_batch(&items(&[b"warm"])), ok(&["warm"]));
    assert_eq!(b.read_batch(&items(&[b"warm"])), ok(&["warm"]));
    let barrier = std::sync::Barrier::new(2);
    std::thread::scope(|scope| {
        for reader in [&a, &b] {
            let barrier = &barrier;
            scope.spawn(move || {
                barrier.wait();
                assert_eq!(reader.read_batch(&items(&[b"x"])), ok(&["x"]));
            });
        }
    });
    assert_eq!(f.count("paddle request"), 2);
    assert_eq!(f.count("ovis request"), 2);
    let overlaps = f.count("paddle overlap") + f.count("ovis overlap");
    assert_eq!(overlaps, 0, "two servers read at once: {:?}", f.log());
}

fn a_server_starts_from_its_resolved_path_with_a_minimal_environment() {
    let f = Fixture::new("echo");
    let spec = parse_spec(&f.spec("paddle"), &f.options()).unwrap();
    let reader = spec.build();
    assert_eq!(reader.read_batch(&items(&[b"a"])), ok(&["a"]));
    let log = f.log();
    let line = |what: &str| {
        log.iter()
            .find_map(|l| l.strip_prefix(&format!("paddle {what} ")))
            .unwrap()
            .to_owned()
    };
    // The exact resolved program (the symlink's target), named as the
    // engine in argv[0].
    let resolved = f.engines.join("paddle-serve").canonicalize().unwrap();
    assert_eq!(Path::new(&line("exe")), resolved);
    assert_eq!(line("argv0"), "paddle-serve");
    // Only the kept variables, though this process has many more. (macOS
    // adds `__CF_USER_TEXT_ENCODING` in every new process itself.)
    let kept = ["HOME", "TMPDIR", "USER"];
    let names = line("env");
    for name in names.split_whitespace() {
        let ok = kept.contains(&name) || name == "__CF_USER_TEXT_ENCODING";
        assert!(ok, "{name} reached the server: {names}");
    }
    assert!(names.contains("HOME"), "{names}");
    assert!(std::env::var_os("PATH").is_some());
}

fn an_empty_batch_starts_nothing() {
    let f = Fixture::new("echo");
    let reader = f.reader(EngineKind::Paddle);
    assert_eq!(reader.read_batch(&[]).len(), 0);
    assert_eq!(f.count("paddle start"), 0);
}

// ---- specs -----------------------------------------------------------------

fn engine_specs_parse_and_check_their_files() {
    let f = Fixture::new("echo");
    let options = f.options();
    let paddle = parse_spec(&f.spec("paddle"), &options).unwrap();
    assert_eq!(paddle.scope, Scope::Block);
    assert_eq!(paddle.label(), f.spec("paddle"));
    let ovis = parse_spec(&f.spec("ovis"), &options).unwrap();
    assert_eq!(ovis.scope, Scope::Page);
    let built = ovis.build();
    assert_eq!(built.batch_limit(), Some(64));
    assert_eq!(built.name(), f.spec("ovis"));
    // A scope prefix still works.
    let prefixed = parse_spec(&format!("page={}", f.spec("paddle")), &options).unwrap();
    assert_eq!(prefixed.scope, Scope::Page);

    // A missing server program names the path it looked for.
    let empty = f.root.join("nothing-here");
    fs::create_dir_all(&empty).unwrap();
    let mut missing = f.options();
    missing.dir = Some(empty.clone());
    let error = parse_spec(&f.spec("paddle"), &missing)
        .unwrap_err()
        .to_string();
    let program = empty.join("paddle-serve").display().to_string();
    assert!(error.contains(&program), "{error}");
    // So does a missing model.
    let error = parse_spec(&format!("engine:ovis#{}", empty.display()), &options)
        .unwrap_err()
        .to_string();
    assert!(error.contains(&empty.display().to_string()), "{error}");
    // Without --engine-dir the program is looked for beside this executable.
    let error = parse_spec(&f.spec("paddle"), &EngineOptions::default())
        .unwrap_err()
        .to_string();
    let beside = std::env::current_exe()
        .unwrap()
        .parent()
        .unwrap()
        .join("paddle-serve");
    assert!(error.contains(&beside.display().to_string()), "{error}");
    // An unknown engine.
    assert!(parse_spec("engine:tesseract", &options).is_err());
    assert!(parse_spec("engine:", &options).is_err());
    // The program is the resolved path of the symlink.
    let resolved = f.engines.join("paddle-serve").canonicalize().unwrap();
    let scand::reader::Backend::Engine(engine) = &paddle.backend else {
        panic!("not an engine spec")
    };
    assert_eq!(engine.program, resolved);
}

fn an_engine_directory_must_be_absolute_and_the_server_safe_to_run() {
    use std::os::unix::fs::PermissionsExt;
    let f = Fixture::new("echo");
    let refused = |dir: PathBuf| {
        let options = EngineOptions {
            dir: Some(dir),
            ..EngineOptions::default()
        };
        parse_spec(&f.spec("paddle"), &options)
            .err()
            .map(|e| e.to_string())
    };
    let empty = refused(PathBuf::new()).expect("an empty directory");
    assert!(empty.contains("empty"), "{empty}");
    let relative = refused(PathBuf::from("engines")).expect("a relative directory");
    assert!(relative.contains("absolute"), "{relative}");
    // A server program that is a plain file: checked, never run.
    let make = |name: &str, file_mode: u32, dir_mode: u32| -> PathBuf {
        let dir = f.root.join(name);
        fs::create_dir_all(&dir).unwrap();
        let program = dir.join("paddle-serve");
        fs::write(&program, b"#!/bin/sh\nexit 1\n").unwrap();
        fs::set_permissions(&program, fs::Permissions::from_mode(file_mode)).unwrap();
        fs::set_permissions(&dir, fs::Permissions::from_mode(dir_mode)).unwrap();
        dir
    };
    assert_eq!(refused(make("fine", 0o755, 0o755)), None);
    for (name, file_mode, dir_mode, word) in [
        ("not-executable", 0o644, 0o755, "executable"),
        ("group-writable", 0o775, 0o755, "writable"),
        ("other-writable", 0o757, 0o755, "writable"),
        ("shared-dir", 0o755, 0o777, "directory is writable"),
        ("group-dir", 0o755, 0o775, "directory is writable"),
    ] {
        let error = refused(make(name, file_mode, dir_mode)).expect(name);
        assert!(error.contains(word), "{name}: {error}");
        assert!(error.contains("may not be run"), "{name}: {error}");
    }
    // A directory in the program's place.
    let dir = f.root.join("dir-program");
    fs::create_dir_all(dir.join("paddle-serve")).unwrap();
    let error = refused(dir).expect("a directory as the program");
    assert!(error.contains("regular file"), "{error}");
    // Put the modes back so the fixture can be removed.
    for name in ["shared-dir", "group-dir"] {
        let _ = fs::set_permissions(f.root.join(name), fs::Permissions::from_mode(0o755));
    }
}

fn every_model_file_must_be_a_regular_file() {
    let f = Fixture::new("echo");
    let options = f.options();
    // Each file the engine loads is required.
    for (engine, file) in [
        ("paddle", "preprocessor_config.json"),
        ("paddle", "tokenizer.json"),
        ("ovis", "tokenizer.json"),
        ("ovis", "config.json"),
    ] {
        let path = f.model.join(file);
        let saved = fs::read(&path).unwrap();
        fs::remove_file(&path).unwrap();
        let error = parse_spec(&f.spec(engine), &options)
            .err()
            .map(|e| e.to_string())
            .unwrap_or_default();
        assert!(error.contains(file), "{engine} without {file}: {error}");
        fs::write(&path, saved).unwrap();
    }
    // Ovis does not load the preprocessor file.
    fs::remove_file(f.model.join("preprocessor_config.json")).unwrap();
    parse_spec(&f.spec("ovis"), &options).unwrap();
    fs::write(f.model.join("preprocessor_config.json"), b"{}").unwrap();
    // A FIFO in a file's place is refused at once, not read (a read would
    // wait for a writer forever).
    for file in ["tokenizer.json", "config.json", "model.safetensors"] {
        let path = f.model.join(file);
        let saved = fs::read(&path).unwrap();
        fs::remove_file(&path).unwrap();
        let made = std::process::Command::new("/usr/bin/mkfifo")
            .arg(&path)
            .status()
            .unwrap();
        assert!(made.success());
        let started = Instant::now();
        let error = parse_spec(&f.spec("paddle"), &options)
            .err()
            .map(|e| e.to_string())
            .unwrap_or_default();
        assert!(started.elapsed() < Duration::from_secs(2));
        assert!(error.contains(file), "{file}: {error}");
        assert!(error.contains("regular file"), "{file}: {error}");
        fs::remove_file(&path).unwrap();
        fs::write(&path, saved).unwrap();
    }
    // A symlink to a regular file is followed.
    let real = f.root.join("tokenizer-real.json");
    fs::rename(f.model.join("tokenizer.json"), &real).unwrap();
    std::os::unix::fs::symlink(&real, f.model.join("tokenizer.json")).unwrap();
    parse_spec(&f.spec("paddle"), &options).unwrap();
}

/// The program's shutdown, while a job thread is still in a batch (as when
/// the daemon's wait for a running scan runs out): every server is killed
/// and reaped, the batch fails at once, and no server starts after it.
/// It closes this process's registry, so it runs last.
fn stopping_the_servers_kills_every_one_and_starts_no_more() {
    let idle = Fixture::new("echo");
    let idle_reader = idle.reader(EngineKind::Ovis);
    assert_eq!(idle_reader.read_batch(&items(&[b"a"])), ok(&["a"]));
    let idle_pid = pids(&idle, "ovis start ")[0];
    let busy = Fixture::new("hang");
    let busy_reader = busy
        .reader(EngineKind::Paddle)
        .with_timeout(Duration::from_secs(60));
    std::thread::scope(|scope| {
        let job = scope.spawn(|| {
            let started = Instant::now();
            let results = busy_reader.read_batch(&items(&[b"a"]));
            (results, started.elapsed())
        });
        // Wait until the busy server is in its batch.
        let until = Instant::now() + Duration::from_secs(10);
        while pids(&busy, "paddle pids ").len() < 2 {
            assert!(Instant::now() < until, "the batch never started");
            std::thread::sleep(Duration::from_millis(20));
        }
        let stopped = scand::reader::engine::stop_servers();
        assert_eq!(stopped, 2);
        for pid in pids(&busy, "paddle pids ").into_iter().chain([idle_pid]) {
            assert!(gone(pid), "process {pid} outlived the shutdown");
        }
        let (results, took) = job.join().unwrap();
        assert!(results[0].is_err(), "{results:?}");
        assert!(took < Duration::from_secs(10), "{took:?}");
    });
    // No server starts after the shutdown.
    busy.set_mode("echo");
    let results = busy_reader.read_batch(&items(&[b"b"]));
    let Err(error) = &results[0] else {
        panic!("{results:?}")
    };
    assert!(matches!(error, ReadError::Spawn(_)), "{error:?}");
    assert!(
        error.reveal().to_string().contains("shutting down"),
        "{error:?}"
    );
    assert_eq!(busy.count("paddle start"), 1);
}

fn the_same_engine_or_model_twice_is_one_voice() {
    let f = Fixture::new("echo");
    let options = f.options();
    let spec = |s: &str| parse_spec(s, &options).unwrap();
    let duplicate = |a: &str, b: &str| distinct(&[spec(a), spec(b)]).is_err();
    let (paddle, ovis) = (f.spec("paddle"), f.spec("ovis"));
    assert!(duplicate(&paddle, &paddle));
    assert!(duplicate(&paddle, &format!("page={paddle}")));
    // The same model through LM Studio: LM Studio's model id is an alias
    // that cannot be traced to a directory, so the model family decides.
    assert!(duplicate(&paddle, "lmstudio:paddleocr-vl-1.8"));
    assert!(duplicate("lmstudio:PaddleOCR-VL-1.8", &paddle));
    assert!(duplicate(&ovis, "lmstudio:ovisocr2-mlx"));
    let hosted_ovis = "openai:http://127.0.0.1:9/v1#org/OvisOCR2";
    assert!(duplicate(&ovis, hosted_ovis));
    // Different models are different voices.
    assert!(!duplicate(&paddle, &ovis));
    assert!(!duplicate(&paddle, "lmstudio:ovisocr2-mlx"));
    assert!(!duplicate(&ovis, "claude:haiku"));
    // The family decides only against an engine reader: two LM Studio
    // readers of one family are allowed.
    let (a, b) = ("lmstudio:paddleocr-vl-1.8", "lmstudio:paddleocr-vl-1.5");
    assert!(!duplicate(a, b));
}

fn an_engine_cannot_be_a_tiebreak_tier() {
    let f = Fixture::new("echo");
    let engines = f.engines.display().to_string();
    let spec = f.spec("ovis");
    let args = |option: &str| -> Vec<OsString> {
        let list = [
            "--out",
            "o.pdf",
            "--engine-dir",
            &engines,
            option,
            &spec,
            "a.jpg",
        ];
        list.iter().map(OsString::from).collect()
    };
    let error = parse_args(&args("--tiebreak"))
        .err()
        .expect("an engine tier must be refused");
    assert!(error.contains("--tiebreak"), "{error}");
    assert!(error.contains("engine"), "{error}");
    // As a reader it is fine.
    parse_args(&args("--reader")).unwrap();
}

// ---- the pipeline with engine readers ----------------------------------------

/// Cuts every block as the bytes `crop:<n>` where `n` counts crops, or, with
/// `text`, as that text.
struct TextCutter {
    text: Option<String>,
    n: AtomicUsize,
}

impl Cutter for TextCutter {
    fn cut(&self, _image: &[u8], rects: &[PixelRect]) -> Vec<Result<Vec<u8>, String>> {
        rects
            .iter()
            .map(|_| {
                let n = self.n.fetch_add(1, Ordering::SeqCst);
                Ok(self
                    .text
                    .clone()
                    .unwrap_or_else(|| format!("crop:{n}"))
                    .into_bytes())
            })
            .collect()
    }
}

fn corners(r: Rect) -> [Point; 4] {
    let (right, bottom) = (r.x + r.width, r.y + r.height);
    [
        Point { x: r.x, y: r.y },
        Point { x: right, y: r.y },
        Point {
            x: right,
            y: bottom,
        },
        Point { x: r.x, y: bottom },
    ]
}

/// A line of words 20 px per character, 40 px high, at `(x, y)`.
fn line(text: &str, x: f64, y: f64) -> vision::Line {
    let rect = |x: f64, width: f64| Rect {
        x,
        y,
        width,
        height: 40.0,
    };
    let mut at = x;
    let mut words = Vec::new();
    for w in text.split_whitespace() {
        let width = 20.0 * f64::from(u32::try_from(w.chars().count()).unwrap());
        let bounds = rect(at, width);
        words.push(vision::Word {
            text: w.to_owned(),
            bounds,
            corners: corners(bounds),
        });
        at += width + 20.0;
    }
    let bounds = rect(x, at - 20.0 - x);
    vision::Line {
        text: text.to_owned(),
        candidates: vec![text.to_owned()],
        bounds,
        corners: corners(bounds),
        words,
    }
}

const VISION: [&str; 3] = [
    "Complete Template B-l to",
    "support the changes",
    "you made today",
];

fn paragraph(far: bool) -> vision::Page {
    let mut lines: Vec<vision::Line> = VISION
        .iter()
        .zip([100.0, 150.0, 200.0])
        .map(|(t, y)| line(t, 100.0, y))
        .collect();
    if far {
        // A second block far below, so a page has two crops.
        lines.push(line("Page two of the letter", 100.0, 1500.0));
    }
    vision::Page {
        width: 3000,
        height: 3000,
        lines,
    }
}

fn run(
    images: &[Vec<u8>],
    pages: &dyn Fn() -> Vec<vision::Page>,
    readers: &[Box<dyn Reader>],
    cutter: &dyn Cutter,
) -> Vec<PreparedPage> {
    prepare_with(
        images,
        || pages().into_iter().map(Ok).collect(),
        readers,
        &Options {
            keep_readings: true,
            ..Options::default()
        },
        cutter,
    )
    .unwrap()
}

/// Counts its per-item calls.
struct Hosted(AtomicUsize);

impl Reader for Hosted {
    fn name(&self) -> &'static str {
        "claude:fake"
    }
    fn read(&self, _image: &[u8], _media_type: &str) -> Result<String, ReadError> {
        self.0.fetch_add(1, Ordering::SeqCst);
        Ok("Complete Template B-l to support the changes you made today".to_owned())
    }
}

/// Shares a reader with the test.
struct Shared(Arc<Hosted>);

impl Reader for Shared {
    fn name(&self) -> &str {
        self.0.name()
    }
    fn read(&self, image: &[u8], media_type: &str) -> Result<String, ReadError> {
        self.0.read(image, media_type)
    }
}

fn one_request_per_engine_per_document_chunk() {
    let f = Fixture::new("echo");
    let hosted = Arc::new(Hosted(AtomicUsize::new(0)));
    let readers: Vec<Box<dyn Reader>> = vec![
        Box::new(f.reader(EngineKind::Paddle)),
        Box::new(f.reader(EngineKind::Ovis).with_batch_limit(2)),
        Box::new(Shared(Arc::clone(&hosted))),
    ];
    let images: Vec<Vec<u8>> = (0..5).map(|p| format!("page {p}").into_bytes()).collect();
    let cutter = TextCutter {
        text: None,
        n: AtomicUsize::new(0),
    };
    let pages = || (0..5).map(|_| paragraph(true)).collect();
    let pages = run(&images, &pages, &readers, &cutter);
    assert_eq!(pages.len(), 5);
    // 10 crops in one request of at most 48; 5 pages in requests of 2, 2, 1.
    let log = f.log();
    let requests = |engine: &str| -> Vec<usize> {
        log.iter()
            .filter_map(|l| l.strip_prefix(&format!("{engine} request ")))
            .map(|rest| rest.split(' ').next().unwrap().parse().unwrap())
            .collect()
    };
    assert_eq!(requests("paddle"), [10]);
    assert_eq!(requests("ovis"), [2, 2, 1]);
    assert_eq!(f.count("paddle start"), 1);
    assert_eq!(f.count("ovis start"), 1);
    // The hosted reader still made one call per page.
    assert_eq!(hosted.0.load(Ordering::SeqCst), 5);
    for (p, page) in pages.iter().enumerate() {
        let of = |name: &'static str| page.readings.iter().filter(move |o| o.reader == name);
        let ovis = of("engine:ovis").next().unwrap();
        assert_eq!(ovis.result.as_deref(), Ok(format!("page {p}").as_str()));
        let crops = of("engine:paddle").filter(|o| o.result.is_ok()).count();
        assert_eq!(crops, 2);
    }
}

/// What the server saw of a document with no strip options: the request
/// header exactly as written and the images in it (whole block crops, and
/// the resolution cap as the only option).
fn default_options_send_the_requests_of_before() {
    let f = Fixture::new("echo");
    let readers: Vec<Box<dyn Reader>> = vec![Box::new(f.reader(EngineKind::Paddle))];
    let cutter = TextCutter {
        text: None,
        n: AtomicUsize::new(0),
    };
    let images = [b"page".to_vec()];
    let _ = run(&images, &|| vec![paragraph(true)], &readers, &cutter);
    let log = f.log();
    let headers: Vec<&str> = log
        .iter()
        .filter_map(|l| l.strip_prefix("paddle header "))
        .collect();
    // The header exactly as the reader writes it by default.
    let golden = "{\"id\":0,\"items\":[{\"id\":0,\"len\":6},{\"id\":1,\"len\":6}],\
                  \"options\":{\"pixel_scale\":0.6666666666666666},\"type\":\"read\"}";
    assert_eq!(headers, [golden]);
    let sent: Vec<&str> = log
        .iter()
        .filter_map(|l| l.strip_prefix("paddle images "))
        .collect();
    assert_eq!(sent, ["crop:0|crop:1"]);
}

/// The same for the page reader: with no page input option, the request is
/// the plain header (the page cap as the only option) and the page bytes as
/// given, and the cutter is never asked to reshape anything.
fn default_options_send_the_ovis_requests_of_before() {
    let f = Fixture::new("echo");
    let readers: Vec<Box<dyn Reader>> = vec![Box::new(f.reader(EngineKind::Ovis))];
    let cutter = ReshapeCutter::default();
    let images = [b"page".to_vec()];
    let pages = run(&images, &|| vec![paragraph(false)], &readers, &cutter);
    let log = f.log();
    let headers: Vec<&str> = log
        .iter()
        .filter_map(|l| l.strip_prefix("ovis header "))
        .collect();
    // The header exactly as the reader writes it by default.
    let golden = "{\"id\":0,\"items\":[{\"id\":0,\"len\":4}],\
                  \"options\":{\"max_pixels\":4194304},\"type\":\"read\"}";
    assert_eq!(headers, [golden]);
    let sent: Vec<&str> = log
        .iter()
        .filter_map(|l| l.strip_prefix("ovis images "))
        .collect();
    assert_eq!(sent, ["page"]);
    assert_eq!(cutter.reshaped.load(Ordering::SeqCst), 0);
    assert!(matches!(pages[0].summary.page_inputs.as_slice(), []));
}

/// A cutter that reshapes every page into the bytes `reshaped` (after
/// showing `decide` a white page of the size Vision reads), and counts the
/// pages it reshaped.
#[derive(Default)]
struct ReshapeCutter {
    reshaped: AtomicUsize,
}

impl Cutter for ReshapeCutter {
    fn cut(&self, _image: &[u8], rects: &[PixelRect]) -> Vec<Result<Vec<u8>, String>> {
        rects.iter().map(|_| Ok(b"crop".to_vec())).collect()
    }

    fn reshape_page(
        &self,
        _image: &[u8],
        decide: &mut dyn FnMut(&scand::imageio::RgbaImage) -> Option<scand::imageio::PageShape>,
    ) -> Result<Option<Vec<u8>>, String> {
        let white = scand::imageio::RgbaImage::new(3000, 3000, vec![255; 36_000_000]).unwrap();
        Ok(decide(&white).map(|_| {
            self.reshaped.fetch_add(1, Ordering::SeqCst);
            b"reshaped".to_vec()
        }))
    }
}

/// With a page input option the engine is sent the reshaped page and the
/// same options as without one (`max_pixels` is the reader's own), and each
/// option works alone.
fn each_page_input_option_alone_sends_a_reshaped_page() {
    for (compact, glyph_px) in [(true, 0), (false, 16), (true, 16)] {
        let f = Fixture::new("echo");
        let reader = f
            .reader(EngineKind::Ovis)
            .with_ovis_compact(compact)
            .with_ovis_glyph_px(glyph_px);
        let readers: Vec<Box<dyn Reader>> = vec![Box::new(reader)];
        let cutter = ReshapeCutter::default();
        let images = [b"page".to_vec()];
        let pages = run(&images, &|| vec![paragraph(false)], &readers, &cutter);
        let log = f.log();
        let headers: Vec<&str> = log
            .iter()
            .filter_map(|l| l.strip_prefix("ovis header "))
            .collect();
        let golden = "{\"id\":0,\"items\":[{\"id\":0,\"len\":8}],\
                      \"options\":{\"max_pixels\":4194304},\"type\":\"read\"}";
        assert_eq!(headers, [golden], "compact {compact}, glyph {glyph_px}");
        let sent: Vec<&str> = log
            .iter()
            .filter_map(|l| l.strip_prefix("ovis images "))
            .collect();
        assert_eq!(sent, ["reshaped"]);
        assert_eq!(cutter.reshaped.load(Ordering::SeqCst), 1);
        let text = pages[0].summary.to_string();
        assert!(text.contains("page input (engine:ovis): kept"), "{text}");
    }
}

/// Through the pipeline: an `ovis` reader with `ovis_spec` whose pages wait
/// for Vision (here reshaped) gets each page's Vision text as its hint,
/// lines joined with newlines; one without `ovis_spec` gets none (and the
/// pipeline makes none).
fn pages_sent_after_vision_carry_its_text_as_the_hint() {
    for spec in [true, false] {
        let f = Fixture::new("spec");
        let reader = f
            .reader(EngineKind::Ovis)
            .with_ovis_compact(true)
            .with_ovis_spec(spec);
        let readers: Vec<Box<dyn Reader>> = vec![Box::new(reader)];
        let cutter = ReshapeCutter::default();
        let images = [b"page".to_vec()];
        run(&images, &|| vec![paragraph(false)], &readers, &cutter);
        let headers = headers_of(&f, "ovis");
        assert_eq!(headers.len(), 1, "spec {spec}");
        let hint = headers[0]["items"][0].get("hint_text").cloned();
        if spec {
            assert!(
                hint == Some(json!(VISION.join("\n"))),
                "the request's hint is not Vision's text"
            );
            assert_eq!(headers[0]["options"]["spec"], true);
        } else {
            assert!(hint.is_none(), "a hint without spec");
            assert!(headers[0]["options"].get("spec").is_none());
        }
    }
}

/// Whether the fake server's log gets a line starting with `prefix` within
/// ten seconds.
fn logged_soon(f: &Fixture, prefix: &str) -> bool {
    let until = Instant::now() + Duration::from_secs(10);
    while Instant::now() < until {
        if f.count(prefix) > 0 {
            return true;
        }
        std::thread::sleep(Duration::from_millis(10));
    }
    false
}

/// Through the pipeline, a page stored upright in a run without pairing
/// (handed to the engine before Vision answers): with `ovis_spec` its
/// server starts while Vision reads, and the request goes once Vision has
/// answered, with the page's text as its hint; without it the request goes
/// while Vision reads.
fn an_upright_page_waits_for_vision_only_for_its_hint() {
    for spec in [true, false] {
        let f = Fixture::new("spec");
        let reader = f.reader(EngineKind::Ovis).with_ovis_spec(spec);
        let readers: Vec<Box<dyn Reader>> = vec![Box::new(reader)];
        let images = [b"page".to_vec()];
        let mut during_vision = (false, false);
        let pages = prepare_with(
            &images,
            || {
                // The server is started while Vision works; the request
                // waits for Vision only with hints.
                let started = logged_soon(&f, "ovis start");
                let sent = if spec {
                    f.count("ovis request") > 0
                } else {
                    logged_soon(&f, "ovis request")
                };
                during_vision = (started, sent);
                vec![Ok(paragraph(false))]
            },
            &readers,
            &Options {
                keep_readings: true,
                ..Options::default()
            },
            &TextCutter {
                text: None,
                n: AtomicUsize::new(0),
            },
        )
        .unwrap();
        assert_eq!(during_vision, (true, !spec), "spec {spec}");
        assert!(pages[0].readings.iter().all(|r| r.result.is_ok()));
        let headers = headers_of(&f, "ovis");
        assert_eq!(headers.len(), 1, "spec {spec}");
        let want = spec.then(|| VISION.join("\n"));
        assert!(
            hint_texts(&headers[0]) == [want],
            "spec {spec}: the request's hint is not Vision's text"
        );
    }
}

/// A page the cutter cannot reshape is read unreshaped, with the plain
/// request, and the summary says it was left as scanned.
fn a_page_that_cannot_be_reshaped_is_sent_as_scanned() {
    let f = Fixture::new("echo");
    let reader = f.reader(EngineKind::Ovis).with_ovis_compact(true);
    let readers: Vec<Box<dyn Reader>> = vec![Box::new(reader)];
    let cutter = TextCutter {
        text: None,
        n: AtomicUsize::new(0),
    };
    let images = [b"page".to_vec()];
    let pages = run(&images, &|| vec![paragraph(false)], &readers, &cutter);
    let sent: Vec<String> = f
        .log()
        .iter()
        .filter_map(|l| l.strip_prefix("ovis images ").map(str::to_owned))
        .collect();
    assert_eq!(sent, ["page"]);
    let text = pages[0].summary.to_string();
    assert!(
        text.contains("page input (engine:ovis): left as scanned"),
        "{text}"
    );
}

// ---- strips and the input floor ------------------------------------------------

/// Twelve lines of one block at 50 px pitch (boxes 100..140, 150..190, ...).
fn tall_block() -> vision::Page {
    let lines = (0..12)
        .map(|i| {
            line(
                "Complete Template B-l to support",
                100.0,
                100.0 + 50.0 * f64::from(i),
            )
        })
        .collect();
    vision::Page {
        width: 3000,
        height: 3000,
        lines,
    }
}

/// Cuts a crop as the text `strip:y:height`, and gives the pixels of the
/// lines of [`tall_block`]: ink in the rows of each line's box, a few columns
/// of its own per line.
struct StripCutter;

impl Cutter for StripCutter {
    fn cut(&self, _image: &[u8], rects: &[PixelRect]) -> Vec<Result<Vec<u8>, String>> {
        rects
            .iter()
            .map(|r| Ok(format!("strip:{}:{}", r.y, r.height).into_bytes()))
            .collect()
    }

    fn cut_gray(
        &self,
        _image: &[u8],
        rects: &[PixelRect],
    ) -> Vec<Result<scand::imageio::GrayImage, String>> {
        rects
            .iter()
            .map(|r| {
                let width = r.width as usize;
                let mut pixels = vec![255_u8; width * r.height as usize];
                for line in 0..12_u32 {
                    let top = 100 + 50 * line;
                    for y in top.max(r.y)..(top + 40).min(r.y + r.height) {
                        let at = (y - r.y) as usize * width + 10 + 8 * (line as usize % 10);
                        pixels[at..at + 6].fill(0);
                    }
                }
                Ok(scand::imageio::GrayImage::new(r.width, r.height, pixels).unwrap())
            })
            .collect()
    }
}

/// The strips of [`tall_block`] at 3 lines each: the block is rows 80 to 710,
/// cut at 245, 395 and 545.
const STRIPS: [&str; 4] = [
    "strip:80:165",
    "strip:245:150",
    "strip:395:150",
    "strip:545:165",
];

/// A reader that cuts strips: no resolution cap, so the whole block counts.
fn striping(f: &Fixture) -> EngineReader {
    f.reader(EngineKind::Paddle)
        .with_paddle_max_dpi(2400)
        .with_paddle_min_pixels(56_448)
        .with_paddle_strip_lines(3)
}

fn requests_of(f: &Fixture) -> Vec<String> {
    f.log()
        .into_iter()
        .filter_map(|l| l.strip_prefix("paddle request ").map(str::to_owned))
        .collect()
}

fn strips_are_one_item_each_and_the_block_reads_as_its_strips_in_order() {
    let f = Fixture::new("echo");
    let readers: Vec<Box<dyn Reader>> = vec![Box::new(striping(&f))];
    let images = [b"page".to_vec()];
    let pages = run(&images, &|| vec![tall_block()], &readers, &StripCutter);
    // One request of four strips, in order, with the smaller floor.
    assert_eq!(requests_of(&f), ["4 {\"min_pixels\":56448}"]);
    let sent: Vec<String> = f
        .log()
        .into_iter()
        .filter_map(|l| l.strip_prefix("paddle images ").map(str::to_owned))
        .collect();
    assert_eq!(sent, [STRIPS.join("|")]);
    // One reading for the block, the strips' texts in order.
    let readings: Vec<_> = pages[0]
        .readings
        .iter()
        .filter(|o| o.reader == "engine:paddle")
        .collect();
    assert_eq!(readings.len(), 1);
    assert_eq!(readings[0].block, Some(0));
    assert_eq!(
        readings[0].result.as_deref(),
        Ok(STRIPS.join("\n").as_str())
    );
    assert_eq!(f.count("paddle start"), 1);
}

fn strips_count_against_the_engines_batch_limit() {
    let f = Fixture::new("echo");
    let readers: Vec<Box<dyn Reader>> = vec![Box::new(striping(&f).with_batch_limit(3))];
    let images = [b"page".to_vec()];
    let pages = run(&images, &|| vec![tall_block()], &readers, &StripCutter);
    // Four strips, three to a request; the block is whole all the same.
    assert_eq!(
        requests_of(&f),
        ["3 {\"min_pixels\":56448}", "1 {\"min_pixels\":56448}"]
    );
    let reading = pages[0]
        .readings
        .iter()
        .find(|o| o.reader == "engine:paddle")
        .unwrap();
    assert_eq!(reading.result.as_deref(), Ok(STRIPS.join("\n").as_str()));
}

/// A [`StripCutter`] whose third crop of a page is not an image the engine
/// can read.
struct Poisoned;

impl Cutter for Poisoned {
    fn cut(&self, image: &[u8], rects: &[PixelRect]) -> Vec<Result<Vec<u8>, String>> {
        let mut cuts = StripCutter.cut(image, rects);
        if let Some(cut) = cuts.get_mut(2) {
            *cut = Ok(b"ERR:not a PNG".to_vec());
        }
        cuts
    }

    fn cut_gray(
        &self,
        image: &[u8],
        rects: &[PixelRect],
    ) -> Vec<Result<scand::imageio::GrayImage, String>> {
        StripCutter.cut_gray(image, rects)
    }
}

fn a_failed_strip_fails_its_block_and_the_server_lives_on() {
    let f = Fixture::new("echo");
    let readers: Vec<Box<dyn Reader>> = vec![Box::new(striping(&f))];
    let images = [b"page".to_vec(), b"page".to_vec()];
    let pages = run(
        &images,
        &|| vec![tall_block(), tall_block()],
        &readers,
        &Poisoned,
    );
    // The third strip of each page's block is poisoned: each block has one
    // outcome, a failed one with the engine's error. One request read all
    // eight strips, and the server lives on.
    for page in &pages {
        let readings: Vec<_> = page
            .readings
            .iter()
            .filter(|o| o.reader == "engine:paddle")
            .collect();
        assert_eq!(readings.len(), 1);
        assert!(
            matches!(readings[0].result, Err(ReadError::Engine(_))),
            "{:?}",
            readings[0]
        );
    }
    assert_eq!(requests_of(&f), ["8 {\"min_pixels\":56448}"]);
    assert_eq!(f.count("paddle start"), 1);
}

fn the_input_floor_is_sent_only_below_the_models_own() {
    let f = Fixture::new("echo");
    let at = |dpi: f64| BatchItem {
        image: b"x",
        media_type: "image/png",
        dpi,
        hint: None,
    };
    // The model's own floor is the server's default: not sent, so the
    // request holds the resolution cap only.
    let default = f.reader(EngineKind::Paddle).with_paddle_min_pixels(112_896);
    assert_eq!(default.read_batch(&[at(300.0)]).len(), 1);
    // Lower floors are, with and without the resolution cap.
    let low = f.reader(EngineKind::Paddle).with_paddle_min_pixels(56_448);
    assert_eq!(low.read_batch(&[at(300.0)]).len(), 1);
    assert_eq!(low.read_batch(&[at(150.0)]).len(), 1);
    let ovis = f.reader(EngineKind::Ovis).with_paddle_min_pixels(56_448);
    assert_eq!(ovis.read_batch(&[at(300.0)]).len(), 1);
    let log = f.log();
    let options: Vec<&str> = log
        .iter()
        .filter(|l| l.contains(" request "))
        .map(|l| l.splitn(4, ' ').nth(3).unwrap())
        .collect();
    let expected = [
        "{\"pixel_scale\":0.6666666666666666}",
        "{\"min_pixels\":56448,\"pixel_scale\":0.6666666666666666}",
        "{\"min_pixels\":56448}",
        // Ovis has its own option and no floor.
        "{\"max_pixels\":4194304}",
    ];
    assert_eq!(options, expected);
}

/// The request headers the fake server logged, parsed.
fn headers_of(f: &Fixture, engine: &str) -> Vec<Value> {
    let prefix = format!("{engine} header ");
    f.log()
        .iter()
        .filter_map(|l| {
            l.strip_prefix(&prefix)
                .map(|h| serde_json::from_str(h).unwrap())
        })
        .collect()
}

/// The fail-safe of the hint tests' waits for evidence: long enough never
/// to end a healthy run, short enough to end a broken one.
const FAIL_SAFE: Duration = Duration::from_secs(30);

/// Whether a call is seen waiting on `cell` ([`PageHint::waiters`]) within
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

/// The hint texts of a request header's items, in order.
fn hint_texts(header: &Value) -> Vec<Option<String>> {
    header["items"]
        .as_array()
        .unwrap()
        .iter()
        .map(|i| i["hint_text"].as_str().map(str::to_owned))
        .collect()
}

/// An `ovis` reader with `ovis_spec` asks a server that lists `spec` for
/// speculative decoding and sends each page's hint: the request waits until
/// every page's cell is settled, with the server already started (and no
/// request sent) while it waits. A page whose cell was closed (Vision did
/// not read it) or whose hint is empty goes without one; the readings are
/// the same. Building the request spends each cell: its text is released
/// and a later `set` keeps nothing.
fn spec_requests_wait_for_each_pages_hint() {
    let f = Fixture::new("spec");
    let reader = f.reader(EngineKind::Ovis).with_ovis_spec(true);
    assert!(reader.wants_hints());
    let (set, late, empty, closed) = (
        PageHint::new(),
        Arc::new(PageHint::new()),
        PageHint::new(),
        PageHint::new(),
    );
    set.set("Invoice \"42\"\nTotal\tdue \u{e9}".to_owned());
    empty.set(String::new());
    closed.close();
    let images: [&[u8]; 4] = [b"a", b"b", b"c", b"d"];
    let mut batch = items(&images);
    batch[0].hint = Some(&set);
    batch[1].hint = Some(&late);
    batch[2].hint = Some(&empty);
    batch[3].hint = Some(&closed);
    // Vision fills the late cell once the request is seen waiting for it;
    // by then the server is up and no request has been sent.
    let filler = {
        let late = Arc::clone(&late);
        let log = f.model.join("fake-log");
        std::thread::spawn(move || {
            let seen = waited_on(&late);
            let log = fs::read_to_string(log).unwrap_or_default();
            let started = log.lines().filter(|l| l.starts_with("ovis start")).count();
            let requests = log
                .lines()
                .filter(|l| l.starts_with("ovis request"))
                .count();
            late.set("Page two".to_owned());
            (seen, started, requests)
        })
    };
    assert_eq!(reader.read_batch(&batch), ok(&["a", "b", "c", "d"]));
    assert_eq!(
        filler.join().unwrap(),
        (true, 1, 0),
        "waiting, server up, nothing sent"
    );
    let headers = headers_of(&f, "ovis");
    assert_eq!(headers.len(), 1);
    let h = &headers[0];
    assert_eq!(h["options"], json!({"max_pixels": 4_194_304, "spec": true}));
    let want = [
        Some("Invoice \"42\"\nTotal\tdue \u{e9}".to_owned()),
        Some("Page two".to_owned()),
        None,
        None,
    ];
    assert!(
        hint_texts(h) == want,
        "the hints sent are not the 2 set and 2 none"
    );
    // The cells are spent: nothing kept, and a later set keeps nothing.
    for cell in [&set, &*late, &empty, &closed] {
        assert!(cell.is_empty());
        assert_eq!(format!("{cell:?}"), "PageHint(spent)");
    }
    late.set("later".to_owned());
    assert!(late.is_empty());
    assert_eq!(reader.read_batch(&batch[1..2]), ok(&["b"]));
    assert!(
        headers_of(&f, "ovis")[1]["items"][0]
            .get("hint_text")
            .is_none()
    );
    // The server listed `spec`: the reader still wants hints.
    assert!(reader.wants_hints());
    assert!(reader.take_timings().iter().all(|l| !l.contains("warning")));
}

/// A cell closed while the request waits for it (Vision failed the page)
/// ends the wait at once: the page goes without a hint.
fn the_wait_for_a_hint_ends_when_vision_fails_the_page() {
    let f = Fixture::new("spec");
    let reader = f.reader(EngineKind::Ovis).with_ovis_spec(true);
    let hint = PageHint::new();
    let mut batch = items(&[b"a"]);
    batch[0].hint = Some(&hint);
    let started = Instant::now();
    let (results, seen) = std::thread::scope(|scope| {
        let closer = scope.spawn(|| {
            let seen = waited_on(&hint);
            assert!(hint.close());
            seen
        });
        let results = reader.read_batch(&batch);
        (results, closer.join().unwrap())
    });
    let took = started.elapsed();
    assert!(seen, "the request waited for the hint");
    assert_eq!(results, ok(&["a"]));
    assert!(took < FAIL_SAFE, "{took:?}");
    assert!(
        hint_texts(&headers_of(&f, "ovis")[0]) == [None],
        "a hint for a page Vision failed"
    );
}

/// A stop while the request waits for its hints ends the wait: no request
/// is sent and the items fail as stopped (the server, which has no request
/// in flight, is not killed and uses no restart).
fn a_stop_ends_the_wait_for_hints_without_a_request() {
    let f = Fixture::new("spec");
    let reader = f.reader(EngineKind::Ovis).with_ovis_spec(true);
    let stop = std::sync::atomic::AtomicBool::new(false);
    let hint = PageHint::new();
    let mut batch = items(&[b"a", b"b"]);
    batch[0].hint = Some(&hint);
    let started = Instant::now();
    let (results, seen) = std::thread::scope(|scope| {
        let raiser = scope.spawn(|| {
            let seen = waited_on(&hint);
            stop.store(true, Ordering::SeqCst);
            seen
        });
        let results = reader.read_batch_until(&batch, Some(&stop));
        (results, raiser.join().unwrap())
    });
    let took = started.elapsed();
    assert!(seen, "the request waited for the hint");
    assert!(took < FAIL_SAFE, "{took:?}");
    assert_eq!(results, vec![Err(ReadError::Stopped); 2]);
    assert_eq!(f.count("ovis start"), 1);
    assert_eq!(f.count("ovis request"), 0);
    assert!(!hint.is_settled(), "a stop settles no cell");
    // The next document reads normally, on the same server.
    assert!(hint.close());
    assert_eq!(reader.read_batch(&batch), ok(&["a", "b"]));
    assert_eq!(f.count("ovis start"), 1);
}

/// Past the hint timeout, a page whose cell never settled is sent without
/// a hint (its cell is closed, so a later fill keeps nothing), and the
/// run's log gets a warning of counts only. Nothing settles the cell: the
/// deadline alone ends the wait.
fn past_the_hint_timeout_a_page_goes_without_its_hint_and_the_log_says_so() {
    let f = Fixture::new("spec");
    let timeout = Duration::from_millis(300);
    let reader = f
        .reader(EngineKind::Ovis)
        .with_ovis_spec(true)
        .with_hint_timeout(timeout);
    let (never, set) = (PageHint::new(), PageHint::new());
    set.set("Invoice 42".to_owned());
    let mut batch = items(&[b"a", b"b"]);
    batch[0].hint = Some(&never);
    batch[1].hint = Some(&set);
    let started = Instant::now();
    assert_eq!(reader.read_batch(&batch), ok(&["a", "b"]));
    let took = started.elapsed();
    assert!(took >= timeout && took < FAIL_SAFE, "{took:?}");
    assert!(
        hint_texts(&headers_of(&f, "ovis")[0]) == [None, Some("Invoice 42".to_owned())],
        "the hints sent are not none and the 1 set"
    );
    never.set("too late".to_owned());
    assert!(never.is_empty());
    let lines = reader.take_timings();
    let warnings: Vec<&String> = lines.iter().filter(|l| l.contains("warning")).collect();
    assert_eq!(
        warnings,
        ["engine:ovis: warning: 1 hint did not come within 0.3 s"]
    );
    assert!(
        lines.iter().all(|l| !l.contains("Invoice")),
        "a timings line holds a hint"
    );
    // The warning is taken once.
    assert!(reader.take_timings().iter().all(|l| !l.contains("warning")));
}

/// The wait for hints counts from the start of the batch call: a call
/// whose hint deadline passed while it waited for the GPU (another
/// document's request held it) sends its page as soon as it has the GPU,
/// without the hint it lacks, and does not wait again.
fn the_hint_deadline_counts_from_the_start_of_the_call() {
    let busy = Fixture::new("hang");
    let holder = busy
        .reader(EngineKind::Paddle)
        .with_timeout(Duration::from_secs(60));
    let f = Fixture::new("spec");
    let timeout = Duration::from_secs(3);
    let reader = f
        .reader(EngineKind::Ovis)
        .with_ovis_spec(true)
        .with_hint_timeout(timeout);
    // Its server is up before the GPU is taken.
    assert_eq!(reader.read_batch(&items(&[b"warm"])), ok(&["warm"]));
    let held = std::sync::atomic::AtomicBool::new(false);
    let hint = PageHint::new();
    let (results, after, waited_for_gpu) = std::thread::scope(|scope| {
        let holding = scope.spawn(|| holder.read_batch_until(&items(&[b"a"]), Some(&held)));
        let until = Instant::now() + FAIL_SAFE;
        while pids(&busy, "paddle pids ").len() < 2 {
            assert!(Instant::now() < until, "the holding request never started");
            std::thread::sleep(Duration::from_millis(20));
        }
        let (calling, called) = std::sync::mpsc::channel();
        let (hint, reader) = (&hint, &reader);
        let job = scope.spawn(move || {
            let mut batch = items(&[b"x"]);
            batch[0].hint = Some(hint);
            calling.send(Instant::now()).unwrap();
            let results = reader.read_batch(&batch);
            (results, Instant::now())
        });
        // Hold the GPU until well past the call's hint deadline.
        let called = called.recv().unwrap();
        let release = called + timeout + Duration::from_millis(500);
        std::thread::sleep(release.saturating_duration_since(Instant::now()));
        let waited_for_gpu = !job.is_finished();
        let released = Instant::now();
        held.store(true, Ordering::SeqCst);
        let (results, done) = job.join().unwrap();
        let _ = holding.join().unwrap();
        (
            results,
            done.saturating_duration_since(released),
            waited_for_gpu,
        )
    });
    assert!(waited_for_gpu, "the call did not wait for the GPU");
    assert_eq!(results, ok(&["x"]));
    assert!(after < timeout, "it waited for its hint again: {after:?}");
    let headers = headers_of(&f, "ovis");
    assert_eq!(headers.len(), 2);
    assert!(
        hint_texts(&headers[1]) == [None],
        "a hint for a page whose deadline passed"
    );
    assert!(hint.is_settled());
    let warnings: Vec<String> = reader
        .take_timings()
        .into_iter()
        .filter(|l| l.contains("warning"))
        .collect();
    assert_eq!(
        warnings,
        ["engine:ovis: warning: 1 hint did not come within 3 s"]
    );
}

/// While one reader's request waits for its hints, it holds no GPU: another
/// reader's request is read meanwhile, with the first one's cell still
/// unsettled.
fn another_reader_reads_while_one_waits_for_its_hints() {
    let f = Fixture::new("spec");
    let waiting = f.reader(EngineKind::Ovis).with_ovis_spec(true);
    let g = Fixture::new("echo");
    let other = g.reader(EngineKind::Paddle);
    let hint = PageHint::new();
    let (first, second, read_meanwhile) = std::thread::scope(|scope| {
        let first = scope.spawn(|| {
            let mut batch = items(&[b"a"]);
            batch[0].hint = Some(&hint);
            waiting.read_batch(&batch)
        });
        assert!(waited_on(&hint), "the request waits for its hint");
        let second = scope.spawn(|| other.read_batch(&items(&[b"x"])));
        let until = Instant::now() + FAIL_SAFE;
        while !second.is_finished() && Instant::now() < until {
            std::thread::sleep(Duration::from_millis(10));
        }
        let read_meanwhile = second.is_finished() && !hint.is_settled() && !first.is_finished();
        hint.set("Page one".to_owned());
        (
            first.join().unwrap(),
            second.join().unwrap(),
            read_meanwhile,
        )
    });
    assert!(read_meanwhile, "the other reader waited for the first");
    assert_eq!(second, ok(&["x"]));
    assert_eq!(first, ok(&["a"]));
    assert!(
        hint_texts(&headers_of(&f, "ovis")[0]) == [Some("Page one".to_owned())],
        "the waiting request did not carry its hint"
    );
}

/// Whether the child process `pid` has exited (not yet reaped: the reader
/// reaps it), within [`FAIL_SAFE`].
fn exited(pid: u32) -> bool {
    use rustix::process::{Pid, WaitId, WaitIdOptions, waitid};
    let pid = Pid::from_raw(i32::try_from(pid).unwrap()).unwrap();
    let options = WaitIdOptions::EXITED | WaitIdOptions::NOHANG | WaitIdOptions::NOWAIT;
    let until = Instant::now() + FAIL_SAFE;
    while Instant::now() < until {
        if matches!(waitid(WaitId::Pid(pid), options), Ok(Some(_))) {
            return true;
        }
        std::thread::sleep(Duration::from_millis(5));
    }
    false
}

/// A server that exits while its request waits for hints is replaced, and
/// the replacement's hello governs the request: its limits pack the pages
/// (8 bytes a request: 2 pages, then 1) and, as it does not list `spec`,
/// the pages go plain, without their hints and without another wait.
fn a_server_that_exits_during_the_wait_is_replaced_and_its_hello_governs() {
    let f = Fixture::new("spec");
    let reader = f.reader(EngineKind::Ovis).with_ovis_spec(true);
    let hints = [PageHint::new(), PageHint::new(), PageHint::new()];
    let images: [&[u8]; 3] = [b"aaaa", b"bbbb", b"cccc"];
    let mut batch = items(&images);
    for (item, hint) in batch.iter_mut().zip(&hints) {
        item.hint = Some(hint);
    }
    let (results, gone_while_waiting) = std::thread::scope(|scope| {
        let job = scope.spawn(|| reader.read_batch(&batch));
        assert!(waited_on(&hints[0]), "the request waits for its hints");
        f.set_mode("small-limits");
        let pid = pids(&f, "ovis start ")[0];
        let pid_t = rustix::process::Pid::from_raw(i32::try_from(pid).unwrap()).unwrap();
        rustix::process::kill_process(pid_t, rustix::process::Signal::KILL).unwrap();
        let gone_while_waiting = exited(pid) && !job.is_finished();
        // Vision's text comes now.
        for hint in &hints {
            hint.set("Page".to_owned());
        }
        (job.join().unwrap(), gone_while_waiting)
    });
    assert!(
        gone_while_waiting,
        "the server did not exit during the wait"
    );
    assert_eq!(results, ok(&["aaaa", "bbbb", "cccc"]));
    assert_eq!(f.count("ovis start"), 2);
    let headers = headers_of(&f, "ovis");
    let sizes: Vec<usize> = headers
        .iter()
        .map(|h| h["items"].as_array().unwrap().len())
        .collect();
    assert_eq!(sizes, [2, 1]);
    for h in &headers {
        assert!(
            h["options"].get("spec").is_none(),
            "spec asked of a server without it"
        );
        assert!(
            hint_texts(h).iter().all(Option::is_none),
            "a hint sent to a server without spec"
        );
    }
    assert!(!reader.wants_hints());
}

/// A batch split into requests (here 2 pages each) waits, before each, only
/// for that request's own pages: the first request, whose pages have their
/// hints, is sent while the third page's cell is still unsettled.
fn a_split_batch_waits_only_for_the_request_whose_pages_lack_their_hints() {
    let f = Fixture::new("spec");
    let reader = f
        .reader(EngineKind::Ovis)
        .with_ovis_spec(true)
        .with_batch_limit(2);
    let hints = [PageHint::new(), PageHint::new(), PageHint::new()];
    hints[0].set("Page one".to_owned());
    hints[1].set("Page two".to_owned());
    let images: [&[u8]; 3] = [b"a", b"b", b"c"];
    let mut batch = items(&images);
    for (item, hint) in batch.iter_mut().zip(&hints) {
        item.hint = Some(hint);
    }
    let (results, sent_before) = std::thread::scope(|scope| {
        let job = scope.spawn(|| reader.read_batch(&batch));
        assert!(
            waited_on(&hints[2]),
            "the second request waits for its hint"
        );
        let sent_before = f.count("ovis request");
        hints[2].set("Page three".to_owned());
        (job.join().unwrap(), sent_before)
    });
    assert_eq!(sent_before, 1, "requests sent while the third page waited");
    assert_eq!(results, ok(&["a", "b", "c"]));
    let headers = headers_of(&f, "ovis");
    assert_eq!(headers.len(), 2);
    let sent: Vec<Vec<Option<String>>> = headers.iter().map(hint_texts).collect();
    let want = vec![
        vec![Some("Page one".to_owned()), Some("Page two".to_owned())],
        vec![Some("Page three".to_owned())],
    ];
    assert!(
        sent == want,
        "the requests did not carry their pages' hints"
    );
}

/// A reader that does not want hints never waits for a cell that is not
/// settled: `ovis` without `ovis_spec`, `ovis` to a server that does not
/// offer `spec` (its hello has no `options` list, or the server was started
/// with `--no-spec`), `paddle`.
fn a_reader_that_wants_no_hints_never_waits_for_one() {
    for (kind, mode, spec) in [
        (EngineKind::Ovis, "spec", false),
        (EngineKind::Ovis, "echo", true),
        (EngineKind::Ovis, "old-hello", true),
        (EngineKind::Paddle, "spec", true),
    ] {
        let f = Fixture::new(mode);
        let reader = f
            .reader(kind)
            .with_ovis_spec(spec)
            .with_hint_timeout(Duration::from_secs(30));
        let hint = PageHint::new();
        let mut batch = items(&[b"a"]);
        batch[0].hint = Some(&hint);
        let started = Instant::now();
        assert_eq!(reader.read_batch(&batch), ok(&["a"]), "{mode}");
        assert!(
            started.elapsed() < Duration::from_secs(10),
            "{mode} {spec}: waited"
        );
        assert!(
            reader.take_timings().iter().all(|l| !l.contains("warning")),
            "{mode}"
        );
    }
}

/// Without `ovis_spec`, or to a server that does not list `spec` (its hello
/// has no `options` list, or the server was started with `--no-spec`), the
/// request is the plain one: no `spec`, no `hint_text`. Once a server has
/// left `spec` out of its hello the reader does not want hints (none are
/// made for the rest of the run), and a hint it was given is released all
/// the same.
fn plain_requests_carry_no_spec_and_no_hints() {
    for (mode, spec) in [("spec", false), ("echo", true), ("old-hello", true)] {
        let hint = scand::reader::PageHint::new();
        hint.set("text".to_owned());
        let f = Fixture::new(mode);
        let reader = f.reader(EngineKind::Ovis).with_ovis_spec(spec);
        assert_eq!(reader.wants_hints(), spec, "{mode}");
        let images: [&[u8]; 1] = [b"a"];
        let mut batch = items(&images);
        batch[0].hint = Some(&hint);
        assert_eq!(reader.read_batch(&batch), ok(&["a"]), "{mode}");
        assert!(!reader.wants_hints(), "{mode}: no hints wanted any more");
        // A reader with `ovis_spec` spends the cell; one without leaves it.
        assert_eq!(hint.is_empty(), spec, "{mode}");
        let h = &headers_of(&f, "ovis")[0];
        assert_eq!(
            h["options"],
            json!({"max_pixels": 4_194_304}),
            "{mode} spec {spec}"
        );
        assert!(
            h["items"][0].get("hint_text").is_none(),
            "{mode} spec {spec}"
        );
    }
    // A paddle reader never sends either, whatever it is given.
    let f = Fixture::new("spec");
    let paddle = f.reader(EngineKind::Paddle).with_ovis_spec(true);
    assert!(!paddle.wants_hints());
    let hint = scand::reader::PageHint::new();
    hint.set("text".to_owned());
    let images: [&[u8]; 1] = [b"a"];
    let mut batch = items(&images);
    batch[0].hint = Some(&hint);
    assert_eq!(paddle.read_batch(&batch), ok(&["a"]));
    assert_eq!(hint.len(), 4, "a paddle reader leaves the cell alone");
    assert!(
        headers_of(&f, "paddle")[0]["items"][0]
            .get("hint_text")
            .is_none()
    );
}

/// Hints are cut to the server's 32 KiB at a character boundary, and left
/// out (from the last item back) where they would make the header larger
/// than the server takes (1 MiB): the items and images are sent all the same.
fn hints_are_bounded_per_item_and_per_header() {
    let f = Fixture::new("spec");
    let reader = f.reader(EngineKind::Ovis).with_ovis_spec(true);
    // 40 items with 30 000 escaped characters each (60 KB as JSON, under the
    // item bound) and one of 40 000 two-byte characters (over it: the cell
    // keeps the bound only).
    let quoted: Vec<PageHint> = (0..40)
        .map(|_| {
            let hint = PageHint::new();
            hint.set("\"".repeat(30_000));
            hint
        })
        .collect();
    let long = PageHint::new();
    long.set("\u{e9}".repeat(40_000));
    assert_eq!(long.len(), scand::reader::engine::MAX_HINT_BYTES);
    let images: Vec<Vec<u8>> = (0..41).map(|i| format!("p{i}").into_bytes()).collect();
    let refs: Vec<&[u8]> = images.iter().map(Vec::as_slice).collect();
    let mut batch = items(&refs);
    batch[0].hint = Some(&long);
    for (item, hint) in batch[1..].iter_mut().zip(&quoted) {
        item.hint = Some(hint);
    }
    let want: Vec<String> = (0..41).map(|i| format!("p{i}")).collect();
    let want: Vec<&str> = want.iter().map(String::as_str).collect();
    assert_eq!(reader.read_batch(&batch), ok(&want));
    let raw = f
        .log()
        .into_iter()
        .find_map(|l| l.strip_prefix("ovis header ").map(str::to_owned))
        .unwrap();
    assert!(
        raw.len() <= scand::reader::engine::MAX_HEADER_BYTES,
        "header of {} bytes",
        raw.len()
    );
    let h: Value = serde_json::from_str(&raw).unwrap();
    let hints: Vec<Option<&str>> = h["items"]
        .as_array()
        .unwrap()
        .iter()
        .map(|i| i["hint_text"].as_str())
        .collect();
    assert_eq!(hints.len(), 41);
    assert_eq!(
        hints[0].map(str::len),
        Some(scand::reader::engine::MAX_HINT_BYTES)
    );
    let sent = hints.iter().filter(|h| h.is_some()).count();
    assert!(sent > 1 && sent < 41, "{sent} hints sent");
    assert!(
        hints[..sent].iter().all(Option::is_some) && hints[sent..].iter().all(Option::is_none),
        "the first hints that fit"
    );
}

fn an_old_server_is_refused_a_lowered_floor_before_any_page_is_sent() {
    let f = Fixture::new("old-hello");
    let reader = f.reader(EngineKind::Paddle).with_paddle_min_pixels(56_448);
    reader.begin_document();
    for _ in 0..3 {
        let results = reader.read_batch(&items(&[b"a"]));
        assert!(
            matches!(results[0], Err(ReadError::EngineTooOld)),
            "{results:?}"
        );
    }
    let shown = ReadError::EngineTooOld.to_string();
    assert!(
        shown.contains("rebuild and reinstall paddle-serve"),
        "{shown}"
    );
    // No request was ever sent, and after the first the server is not even
    // started again: the refusal uses no restart.
    assert_eq!(f.count("paddle request"), 0, "{:?}", f.log());
    assert_eq!(f.count("paddle start"), 1, "{:?}", f.log());
    let pid = pids(&f, "paddle start ")[0];
    assert!(gone(pid), "the old server still runs");
    // The same server serves a default reader, whose requests never carry
    // the option, so the hello's lack of it does not matter.
    let default = f.reader(EngineKind::Paddle);
    assert_eq!(default.read_batch(&items(&[b"a"])), ok(&["a"]));
    // And an ovis reader ignores a paddle floor altogether.
    let ovis = f.reader(EngineKind::Ovis).with_paddle_min_pixels(56_448);
    assert_eq!(ovis.read_batch(&items(&[b"a"])), ok(&["a"]));
}

fn strips_are_asked_for_only_by_a_paddle_block_reader_with_the_small_floor() {
    let f = Fixture::new("echo");
    let asks = |reader: EngineReader| reader.strip_policy();
    assert_eq!(asks(f.reader(EngineKind::Paddle)), None);
    assert_eq!(
        asks(f.reader(EngineKind::Paddle).with_paddle_strip_lines(4)),
        None,
        "the model's own floor"
    );
    assert_eq!(
        asks(
            f.reader(EngineKind::Paddle)
                .with_paddle_min_pixels(56_448)
                .with_paddle_strip_lines(4)
        ),
        Some(scand::reader::StripPolicy {
            max_lines: 4,
            floor_pixels: 56_448,
            max_dpi: 200
        })
    );
    assert_eq!(
        asks(
            f.reader(EngineKind::Paddle)
                .with_paddle_min_pixels(56_448)
                .with_paddle_strip_lines(4)
                .with_scope(Scope::Page)
        ),
        None
    );
    assert_eq!(
        asks(
            f.reader(EngineKind::Ovis)
                .with_paddle_min_pixels(56_448)
                .with_paddle_strip_lines(4)
        ),
        None
    );
}

fn engine_readings_are_sanitised_and_vote() {
    let f = Fixture::new("echo");
    let marked = "<table><tr><td>Complete Template B-1 to</td></tr>\n\
        <tr><td>support the **changes**</td></tr></table>\nyou\u{a0}made <br> today";
    let readers: Vec<Box<dyn Reader>> = vec![
        Box::new(f.reader(EngineKind::Paddle)),
        Box::new(f.reader(EngineKind::Ovis)),
    ];
    let cutter = TextCutter {
        text: Some(marked.to_owned()),
        n: AtomicUsize::new(0),
    };
    let images = [marked.as_bytes().to_vec()];
    let pages = run(&images, &|| vec![paragraph(false)], &readers, &cutter);
    let summary = &pages[0].summary;
    assert_eq!(summary.discarded, Vec::new(), "{summary}");
    assert_eq!(summary.replaced.len(), 1, "{summary}");
    assert_eq!(summary.replaced[0].text, "B-1");
    assert_eq!(summary.disputed.len(), 0, "{summary}");
}

fn each_request_gets_one_timing_line_of_numbers_only() {
    let f = Fixture::new("echo-timed");
    let reader = f.reader(EngineKind::Paddle);
    assert_eq!(reader.read_batch(&items(&[b"a", b"b"])), ok(&["a", "b"]));
    assert_eq!(reader.read_batch(&items(&[b"c"])), ok(&["c"]));
    let lines = reader.take_timings();
    assert_eq!(lines.len(), 2, "{lines:?}");
    assert!(
        lines[0].starts_with(
            "engine request: engine:paddle #0: 2 items sent; 2 crops, 1 batches, 200 patches, \
             9 steps, 40 tokens, 0 regrows; preparation 0.010 s, vision 0.020 s (waited 0.030 \
             s), prefill 0.040 s, decode 0.050 s, wall 0.200 s; server 0.20 s; host "
        ),
        "{lines:?}"
    );
    assert!(lines[1].contains("#1: 1 items sent; 1 crops,"), "{lines:?}");
    // The line with the page's words never reaches a report.
    assert!(lines.iter().all(|l| !l.contains("Quillwort")), "{lines:?}");
    assert_eq!(reader.take_timings(), Vec::<String>::new());

    let ovis = f.reader(EngineKind::Ovis);
    assert_eq!(ovis.read_batch(&items(&[b"p"])), ok(&["p"]));
    let lines = ovis.take_timings();
    assert_eq!(lines.len(), 1);
    assert!(
        lines[0].contains(
            "1 pages, 1 rows, 9 steps, 40 tokens; preparation 0.010 s (waited 0.001 s), vision \
             0.020 s, embed 0.002 s, prefill 0.040 s, decode 0.050 s (wall 0.060 s), detok \
             0.001 s, wall 0.200 s"
        ),
        "{lines:?}"
    );

    // A server that writes no timings: the line says so, with the host's
    // time; a failed request says it failed.
    let plain = Fixture::new("echo");
    let reader = plain.reader(EngineKind::Paddle);
    assert_eq!(reader.read_batch(&items(&[b"a"])), ok(&["a"]));
    let lines = reader.take_timings();
    assert_eq!(lines.len(), 1, "{lines:?}");
    assert!(
        lines[0].starts_with(
            "engine request: engine:paddle #0: 1 items sent; no phase timings from the server; \
             host "
        ),
        "{lines:?}"
    );
    let crashing = Fixture::new("crash");
    let reader = crashing.reader(EngineKind::Paddle);
    assert!(reader.read_batch(&items(&[b"b"]))[0].is_err());
    let lines = reader.take_timings();
    assert_eq!(lines.len(), 1, "{lines:?}");
    assert!(
        lines[0].starts_with(
            "engine request: engine:paddle #0: 1 items sent, failed; no phase timings from the \
             server; host "
        ),
        "{lines:?}"
    );
}

fn a_run_logs_its_engine_requests_and_stage_timings_without_text() {
    let f = Fixture::new("echo-timed");
    let out = f.root.join("out.pdf");
    let manifest = env!("CARGO_MANIFEST_DIR");
    let page = format!("{manifest}/tests/fixtures/vision/upright.jpg");
    let args: Vec<OsString> = [
        "--out",
        &out.display().to_string(),
        "--engine-dir",
        &f.engines.display().to_string(),
        "--reader",
        &f.spec("paddle"),
        "--reader",
        &f.spec("ovis"),
        "--no-recover-missed",
        &page,
    ]
    .iter()
    .map(OsString::from)
    .collect();
    let mut err = Vec::new();
    let status = run_with(&args, &mut err, &|images| {
        images
            .iter()
            .map(|_| {
                Ok(vision::Page {
                    width: 900,
                    height: 360,
                    lines: vec![line("Complete Template", 20.0, 20.0)],
                })
            })
            .collect()
    });
    let err = String::from_utf8_lossy(&err);
    assert_eq!(status, 0, "{err}");
    let requests: Vec<&str> = err
        .lines()
        .filter(|l| l.starts_with("engine request: "))
        .collect();
    assert_eq!(requests.len(), 2, "{err}");
    let paddle = f.spec("paddle");
    let ovis = f.spec("ovis");
    assert!(
        requests[0].starts_with(&format!(
            "engine request: {paddle} #0: 1 items sent; 1 crops"
        )),
        "{err}"
    );
    assert!(
        requests[1].starts_with(&format!("engine request: {ovis} #0: 1 items sent; 1 pages")),
        "{err}"
    );
    let lanes = format!("timings: lane wait after the cutting: {paddle} ");
    for stage in [
        "timings: vision pass 1 ",
        "; layout+crop+encode ",
        "; correction ",
        &lanes,
        "timings: PDF write ",
    ] {
        assert!(err.contains(stage), "{stage}: {err}");
    }
    assert!(!err.contains("Quillwort"), "{err}");
    assert!(!err.contains("Complete"), "document text in the log: {err}");
}

fn a_failing_engine_still_publishes_the_document() {
    let f = Fixture::new("crash");
    let out = f.root.join("out.pdf");
    let manifest = env!("CARGO_MANIFEST_DIR");
    let page = format!("{manifest}/tests/fixtures/vision/upright.jpg");
    let args: Vec<OsString> = [
        "--out",
        &out.display().to_string(),
        "--engine-dir",
        &f.engines.display().to_string(),
        "--reader",
        &f.spec("paddle"),
        "--reader",
        &f.spec("ovis"),
        &page,
    ]
    .iter()
    .map(OsString::from)
    .collect();
    let mut err = Vec::new();
    let status = run_with(&args, &mut err, &|images| {
        images
            .iter()
            .map(|_| {
                Ok(vision::Page {
                    width: 900,
                    height: 360,
                    lines: vec![line("Complete Template", 20.0, 20.0)],
                })
            })
            .collect()
    });
    let err = String::from_utf8_lossy(&err);
    assert_eq!(status, 0, "{err}");
    assert!(out.exists(), "{err}");
    assert!(err.contains("discarded engine:ovis"), "{err}");
    assert!(err.contains("discarded engine:paddle"), "{err}");
    let private = err.contains("Complete");
    assert!(!private, "document text in the summary: {err}");
}

// ---- the runner --------------------------------------------------------------

/// The tests, by name.
macro_rules! tests {
    ($($test:ident),* $(,)?) => {
        &[$((stringify!($test), $test as fn())),*]
    };
}

const TESTS: &[(&str, fn())] = tests![
    happy_path_one_process_many_batches,
    options_follow_the_resolution_settings,
    per_item_errors_cost_only_their_items,
    wrong_ids,
    too_few_items,
    truncated_frame,
    not_json,
    oversize_reply,
    error_reply,
    a_reading_over_a_mebibyte_is_a_failed_item,
    a_hung_server_is_killed_with_its_group_at_the_deadline,
    the_deadline_grows_with_the_batch,
    a_crashing_server_is_restarted_at_most_once_per_document,
    a_server_that_crashes_once_serves_the_rest_of_the_document,
    a_server_that_cannot_start_fails_the_batch_with_a_start_error,
    dropping_the_reader_ends_its_server,
    a_warm_up_starts_the_server_and_the_first_batch_uses_it,
    a_batch_that_comes_while_the_server_loads_waits_for_it,
    the_two_engines_load_at_the_same_time,
    a_failed_warm_up_costs_the_document_nothing,
    a_stop_gives_up_a_warm_up_and_kills_the_loading_server,
    a_server_that_answers_before_it_has_the_request_fails_the_batch_at_once,
    a_server_that_stops_reading_mid_request_is_killed_at_the_deadline,
    a_frame_no_request_asked_for_breaks_the_protocol,
    a_server_whose_engine_panicked_is_never_used_again,
    the_servers_limits_are_kept,
    a_paddle_request_holds_one_batch_unless_larger_requests_are_opted_in,
    a_server_that_takes_fewer_items_gets_requests_of_its_own_limit,
    a_failed_item_of_a_large_request_costs_only_itself,
    a_server_crash_loses_the_crops_of_its_request_and_joining_makes_that_request_larger,
    a_stop_gives_up_the_request_in_flight_and_kills_its_server,
    a_stop_during_a_partial_write_gives_up_the_request_without_using_the_restart,
    a_stop_during_a_partial_reply_gives_up_the_request_without_using_the_restart,
    a_stop_while_waiting_for_the_gpu_fails_the_items_without_a_request,
    two_documents_at_once_never_share_the_gpu,
    a_server_starts_from_its_resolved_path_with_a_minimal_environment,
    an_empty_batch_starts_nothing,
    engine_specs_parse_and_check_their_files,
    an_engine_directory_must_be_absolute_and_the_server_safe_to_run,
    every_model_file_must_be_a_regular_file,
    the_same_engine_or_model_twice_is_one_voice,
    an_engine_cannot_be_a_tiebreak_tier,
    one_request_per_engine_per_document_chunk,
    default_options_send_the_requests_of_before,
    default_options_send_the_ovis_requests_of_before,
    each_page_input_option_alone_sends_a_reshaped_page,
    a_page_that_cannot_be_reshaped_is_sent_as_scanned,
    strips_are_one_item_each_and_the_block_reads_as_its_strips_in_order,
    strips_count_against_the_engines_batch_limit,
    a_failed_strip_fails_its_block_and_the_server_lives_on,
    the_input_floor_is_sent_only_below_the_models_own,
    spec_requests_wait_for_each_pages_hint,
    the_wait_for_a_hint_ends_when_vision_fails_the_page,
    a_stop_ends_the_wait_for_hints_without_a_request,
    past_the_hint_timeout_a_page_goes_without_its_hint_and_the_log_says_so,
    the_hint_deadline_counts_from_the_start_of_the_call,
    another_reader_reads_while_one_waits_for_its_hints,
    a_server_that_exits_during_the_wait_is_replaced_and_its_hello_governs,
    a_split_batch_waits_only_for_the_request_whose_pages_lack_their_hints,
    a_reader_that_wants_no_hints_never_waits_for_one,
    plain_requests_carry_no_spec_and_no_hints,
    hints_are_bounded_per_item_and_per_header,
    pages_sent_after_vision_carry_its_text_as_the_hint,
    an_upright_page_waits_for_vision_only_for_its_hint,
    an_old_server_is_refused_a_lowered_floor_before_any_page_is_sent,
    strips_are_asked_for_only_by_a_paddle_block_reader_with_the_small_floor,
    engine_readings_are_sanitised_and_vote,
    each_request_gets_one_timing_line_of_numbers_only,
    a_run_logs_its_engine_requests_and_stage_timings_without_text,
    a_failing_engine_still_publishes_the_document,
    // Last: it closes the process's registry of servers.
    stopping_the_servers_kills_every_one_and_starts_no_more,
];

fn main() -> ExitCode {
    let args: Vec<OsString> = std::env::args_os().collect();
    if let Some(code) = fake_dispatch(&args) {
        return code;
    }
    // A filter, as `cargo test NAME` passes it; flags and their numbers are
    // ignored.
    let filter = args
        .iter()
        .skip(1)
        .filter_map(|a| a.to_str())
        .find(|a| !a.starts_with('-') && a.parse::<u64>().is_err());
    let mut failed = Vec::new();
    let mut ran = 0;
    for (name, test) in TESTS {
        if filter.is_some_and(|f| !name.contains(f)) {
            continue;
        }
        ran += 1;
        let passed = catch_unwind(AssertUnwindSafe(test)).is_ok();
        println!("test {name} ... {}", if passed { "ok" } else { "FAILED" });
        if !passed {
            failed.push(*name);
        }
    }
    let verdict = if failed.is_empty() { "ok" } else { "FAILED" };
    println!(
        "\ntest result: {verdict}. {} passed; {} failed",
        ran - failed.len(),
        failed.len()
    );
    if failed.is_empty() {
        ExitCode::SUCCESS
    } else {
        ExitCode::FAILURE
    }
}
