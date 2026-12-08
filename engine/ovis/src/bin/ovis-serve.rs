//! Long-lived server: loads the model once, then answers batch requests from
//! stdin on stdout until stdin closes. Protocol: ARCHITECTURE.md, "Server
//! protocol" (frames, limits, hello, request and reply JSON, exit statuses).
//!
//! Usage: ovis-serve [--model-dir DIR] [--kv-budget-mib N]
//! `--kv-budget-mib` caps the KV cache of a request's decode rows
//! (`ReadOptions::kv_budget`; default 5 GiB = 5120 MiB).
//! stderr carries the load time and one line per request (counts and seconds);
//! never recognised text or image data. No files are read except the model
//! and none are written.

use ovis_engine::serve::{self, Exit, Hello, ItemResult, Request, USAGE};
use ovis_engine::{Engine, ReadOptions, Timings, default_model_dir};
use std::io::Write;
use std::process::ExitCode;
use std::time::Instant;

fn log(line: &str) {
    // Not eprintln!: a closed stderr must not panic the server.
    let _ = writeln!(std::io::stderr(), "ovis-serve: {line}");
}

/// The per-phase line logged before each request's own line: counts and
/// seconds only (GPU phases are command-buffer GPU time, `total` is wall).
fn timings_line(tm: &Timings) -> String {
    format!(
        "timings: {} pages, {} rows, {} steps, {} tokens; prep {:.3} (wait {:.3}), vision {:.3}, embed {:.3}, prefill {:.3}, decode {:.3} gpu / {:.3} wall, detok {:.3}, total {:.3} s",
        tm.pages,
        tm.rows,
        tm.decode_steps,
        tm.out_tokens,
        tm.cpu_prep,
        tm.prep_wait,
        tm.vision,
        tm.embed,
        tm.prefill,
        tm.decode_gpu,
        tm.decode_wall,
        tm.detok,
        tm.total
    )
}

/// Write one frame to stdout, ignoring a closed pipe (the parent is gone).
fn emit(header: &[u8]) {
    let _ = serve::write_frame(&mut std::io::stdout().lock(), header);
}

fn main() -> ExitCode {
    let (model_dir, kv_budget) = match serve::parse_args(std::env::args_os().skip(1)) {
        Ok(a) => (a.model_dir.unwrap_or_else(default_model_dir), a.kv_budget.unwrap_or(ReadOptions::default().kv_budget)),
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
    let loaded = Engine::load(&model_dir).map_err(|e| e.to_string()).and_then(|engine| {
        let hash = serve::model_hash(&model_dir).map_err(|e| e.to_string())?;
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

    // One library call per request: every page of the request goes in
    // together, read in place from the request the handler owns. `serve`
    // catches a panic, answers the request with `"exiting": true` and ends
    // the loop (status 3): a panicked engine is not trusted with another
    // request.
    let handler = |req: Request| -> Vec<ItemResult> {
        let pages: Vec<&[u8]> = req.items.iter().map(|i| i.data.as_slice()).collect();
        let defaults = ReadOptions::default();
        let opts = ReadOptions { max_pixels: req.options.max_pixels.unwrap_or(defaults.max_pixels), kv_budget, ..defaults };
        let (results, tm) = engine.read_pages_timed(&pages, &opts);
        log(&timings_line(&tm));
        serve::map_page_results(results)
    };
    let exit = serve::serve(std::io::stdin().lock(), std::io::stdout().lock(), &hello, log, handler);
    ExitCode::from(exit.code())
}
