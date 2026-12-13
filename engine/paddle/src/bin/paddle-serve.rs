//! Long-lived server: loads the model once, then answers batch requests from
//! stdin on stdout until stdin closes. Protocol: ARCHITECTURE.md, "Server
//! protocol" (frames, limits, hello, request and reply JSON, exit statuses).
//!
//! Usage: paddle-serve [--model-dir DIR]
//! stderr carries the load time and one line per request (counts and seconds);
//! never recognised text or image data. No files are read except the model
//! and none are written.

use paddle_engine::api::{Crop, CropImage, ReadOptions, ReadStats};
use paddle_engine::serve::{self, Exit, Hello, ItemResult, Request, USAGE};
use paddle_engine::{Engine, default_model_dir};
use std::io::Write;
use std::process::ExitCode;
use std::time::Instant;

fn log(line: &str) {
    // Not eprintln!: a closed stderr must not panic the server.
    let _ = writeln!(std::io::stderr(), "paddle-serve: {line}");
}

/// The per-phase line logged before each request's own line: counts and
/// seconds only (GPU phases are command-buffer GPU time, `wall` is wall).
fn timings_line(s: &ReadStats) -> String {
    format!(
        "timings: {} crops, {} batches, {} patches, {} steps, {} tokens, {} regrows; preprocess {:.3}, vision {:.3} (wait {:.3}), prefill {:.3}, decode {:.3}, wall {:.3} s",
        s.crops,
        s.batches,
        s.patches,
        s.decode_steps,
        s.new_tokens,
        s.regrows,
        s.preprocess,
        s.vision_gpu,
        s.vision_wait,
        s.prefill_gpu,
        s.decode_gpu,
        s.wall
    )
}

/// Write one frame to stdout, ignoring a closed pipe (the parent is gone).
fn emit(header: &[u8]) {
    let _ = serve::write_frame(&mut std::io::stdout().lock(), header);
}

fn main() -> ExitCode {
    // Stdin is watched from the start: a client that goes away (closes it,
    // ends or is killed) ends this server within the grace, even while the
    // model loads or a request runs.
    let input = serve::watch_input(std::io::stdin(), serve::ORPHAN_GRACE, || {
        log("stdin closed while busy: ending");
        std::process::exit(i32::from(Exit::Clean.code()));
    });
    let model_dir = match serve::parse_args(std::env::args_os().skip(1)) {
        Ok(dir) => dir.unwrap_or_else(default_model_dir),
        Err(msg) => {
            log(&msg);
            let _ = writeln!(std::io::stderr(), "{USAGE}");
            return ExitCode::from(2);
        }
    };
    // A panic payload can hold text derived from the input: print the place only.
    std::panic::set_hook(Box::new(|info| match info.location() {
        Some(l) => log(&format!("internal error at {}:{}", l.file(), l.line())),
        None => log("internal error"),
    }));

    let t = Instant::now();
    let loaded = match paddle_engine::missing_model_hint(&model_dir) {
        Some(hint) => Err(hint),
        None => Ok(()),
    };
    // The files are opened once (and, in scand's model folder, checked
    // against what the install verified); the model and its hash are read
    // from those descriptors.
    let loaded = loaded.and_then(|()| Engine::load(&model_dir).map_err(|e| e.to_string())).and_then(|engine| {
        let hash = serve::model_hash_files(&engine.files).map_err(|e| e.to_string())?;
        let dir = std::fs::canonicalize(&model_dir).unwrap_or_else(|_| model_dir.clone());
        Ok((engine, Hello { dir: dir.to_string_lossy().into_owned(), hash }))
    });
    let (engine, hello) = match loaded {
        Ok(x) => x,
        Err(msg) => {
            log("model load failed");
            emit(&serve::error_json(None, "load", &msg));
            return ExitCode::from(Exit::Load.code());
        }
    };
    log(&format!("model loaded in {:.2} s", t.elapsed().as_secs_f64()));

    // One library call per request: every crop of the request goes in
    // together, its bytes moved, not copied. `serve` catches a panic, answers
    // the request with `"exiting": true` and ends the loop (status 3): a
    // panicked engine is not trusted with another request.
    let handler = |req: Request| -> Vec<ItemResult> {
        let opts =
            ReadOptions { pixel_scale: req.options.pixel_scale, min_pixels: req.options.min_pixels, ..ReadOptions::default() };
        let crops: Vec<Crop> =
            req.items.into_iter().map(|i| Crop { image: CropImage::Encoded(i.data), max_tokens: None }).collect();
        let (results, stats) = engine.read_crops_with_stats(&crops, &opts);
        log(&timings_line(&stats));
        serve::map_read_results(results)
    };
    let exit = serve::serve(input, std::io::stdout().lock(), &hello, log, handler);
    ExitCode::from(exit.code())
}
