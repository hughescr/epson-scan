//! Long-lived server: loads the model once, then answers batch requests from
//! stdin on stdout until stdin closes. Protocol: ARCHITECTURE.md, "Server
//! protocol" (frames, limits, hello, request and reply JSON, exit statuses).
//!
//! Usage: ovis-serve [--model-dir DIR] [--kv-budget-mib N] [--no-spec]
//! `--kv-budget-mib` caps the KV cache of a request's decode rows
//! (`ReadOptions::kv_budget`; default 5 GiB = 5120 MiB). A request whose
//! options ask for `spec` decodes in speculative verify rounds with live
//! proposals from its items' `hint_text` (`ReadOptions::live`, same text);
//! `--no-spec` leaves `spec` out of the hello (so a client sends neither it
//! nor hints) and decodes every request plain, one that carries them too.
//! stderr carries the load time and one line per request (counts and seconds);
//! never recognised text, hint text or image data. No files are read except
//! the model and none are written.

use ovis_engine::serve::{self, Exit, Hello, ItemResult, Request, USAGE};
use ovis_engine::spec::Live;
use ovis_engine::{Engine, ReadOptions, Timings, default_model_dir, profile};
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

/// After a request decoded in live verify rounds, the line logged after its
/// timings: counts only. `rounds`: verify rounds; `page-rounds`: a page's
/// strip in a round; `accepted`: proposed tokens that were the model's own
/// (a page-round emits its accepted tokens plus one).
fn spec_line(tm: &Timings) -> String {
    let d = &tm.decode;
    let page_rounds: usize = d.round_tokens.iter().sum();
    let round_steps: usize = d.round_rows.iter().sum();
    // A drafter that panicked: its page decoded on without proposals.
    let dropped = if d.dropped > 0 { format!("; {} drafters dropped", d.dropped) } else { String::new() };
    format!(
        "spec: {} pages, {} with a hint; {} rounds, {} plain steps; {page_rounds} page-rounds, {} proposed, {} accepted, {:.3} tokens per page-round{dropped}",
        tm.pages,
        tm.hinted,
        round_steps,
        d.steps - round_steps,
        d.drafted,
        d.accepted,
        (d.accepted + page_rounds) as f64 / page_rounds.max(1) as f64
    )
}

/// With `OVIS_PROFILE` set, the line logged after a request's timings: the
/// request's `total` less the summed phase walls (each wall a run of
/// consecutive command buffers of one phase, first creation to last wait
/// return: `PhaseSum::wall`), and per phase its wall, GPU busy time and GPU
/// idle after commit (`PhaseSum::launch`: GPU idle time before a buffer that
/// started on an idle GPU, from its commit on; the request's first buffer
/// and buffers queued behind others add none).
fn profile_line(s: &profile::Summary, total: f64) -> String {
    let inside: f64 = s.phases.values().map(|p| p.wall).sum();
    let cbs: usize = s.phases.values().map(|p| p.cbs).sum();
    let mut line = format!("profile: {cbs} command buffers; total less phase walls {:.4} s of {total:.4}", (total - inside).max(0.0));
    for (ph, p) in &s.phases {
        line += &format!("; {ph}: wall {:.4}, gpu {:.4}, idle after commit {:.4}", p.wall, p.gpu_busy, p.launch);
    }
    line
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
    let (model_dir, kv_budget, no_spec) = match serve::parse_args(std::env::args_os().skip(1)) {
        Ok(a) => (a.model_dir.unwrap_or_else(default_model_dir), a.kv_budget.unwrap_or(ReadOptions::default().kv_budget), a.no_spec),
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
    // With `spec` on, the tokenizer of live proposals loads beside the model.
    let engine = match ovis_engine::missing_model_hint(&model_dir) {
        Some(hint) => Err(hint),
        None if no_spec => Engine::load(&model_dir).map_err(|e| e.to_string()),
        None => Engine::load_with_tokenizer(&model_dir).map_err(|e| e.to_string()),
    };
    // The files are opened once (and, in scand's model folder, checked
    // against what the install verified); the model and its hash are read
    // from those descriptors.
    let loaded = engine.and_then(|engine| {
        let hash = serve::model_hash_files(engine.model_files()).map_err(|e| e.to_string())?;
        let dir = std::fs::canonicalize(&model_dir).unwrap_or_else(|_| model_dir.clone());
        Ok((engine, Hello { dir: dir.to_string_lossy().into_owned(), hash, spec: !no_spec }))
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
    // Profile records of the load are not a request's.
    let _ = engine.model.gpu.take_profile();

    // One library call per request: every page of the request goes in
    // together, read in place from the request the handler owns. `serve`
    // catches a panic, answers the request with `"exiting": true` and ends
    // the loop (status 3): a panicked engine is not trusted with another
    // request.
    // A request that asks for `spec` (and a server not started with
    // `--no-spec`) decodes in live verify rounds with its items' hints.
    let handler = |mut req: Request| -> Vec<ItemResult> {
        let live = (req.options.spec && !no_spec).then(|| Live { hints: req.items.iter_mut().map(|i| i.hint.take()).collect(), ..Live::default() });
        let pages: Vec<&[u8]> = req.items.iter().map(|i| i.data.as_slice()).collect();
        let defaults = ReadOptions::default();
        let opts = ReadOptions { max_pixels: req.options.max_pixels.unwrap_or(defaults.max_pixels), kv_budget, live, ..defaults };
        let (results, tm) = engine.read_pages_timed(&pages, &opts);
        log(&timings_line(&tm));
        if tm.live {
            log(&spec_line(&tm));
        }
        if let Some(rec) = engine.model.gpu.take_profile() {
            log(&profile_line(&rec.summarize(), tm.total));
        }
        serve::map_page_results(results)
    };
    let exit = serve::serve(input, std::io::stdout().lock(), &hello, log, handler);
    ExitCode::from(exit.code())
}
