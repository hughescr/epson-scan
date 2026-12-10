//! Per-phase timings of the engine slice (preprocess, vision encoder, visual
//! embedding) next to the mlx-vlm baseline.
//!
//! Usage: bench [--pages N] [--runs R] [--profile] [--profile-text] [--attn-sweep [--context L]] [--max-tokens T] [--max-pixels P] [--mlx bench_mlx.json] IMAGE...
//! Pages cycle through the given images; all must resize to one grid
//! (`--max-pixels`, default the card's 2880^2).
//! `--max-tokens T` sizes the decode slots of `--profile-text` and
//! `--attn-sweep` as a job with that token limit would (prompt + T + 1
//! positions; default prompt + 1024).
//! `--attn-sweep` (no vision runs): decode step and attention time at 1..=16
//! rows of the page's prompt length (or `--context L` cached positions), for the attention dispatched over the
//! slot capacity with the plain kernel, and over the longest row with the
//! plain kernel and the pipelined ones (interleaved, min of `--runs`).

use std::time::Instant;

use ovis_engine::preprocess::{self, Grid, MAX_PIXELS, MIN_PIXELS, PATCH_DIM, Rgb8};
use ovis_engine::vision::Precision;
use ovis_engine::{Model, prompt};

struct Args {
    pages: usize,
    runs: usize,
    profile: bool,
    profile_text: bool,
    max_tokens: Option<usize>,
    max_pixels: usize,
    attn_sweep: bool,
    context: Option<usize>,
    precision: Precision,
    mlx: Option<String>,
    dump_vision: Option<String>,
    images: Vec<String>,
}

const USAGE: &str = "usage: bench [--pages N] [--runs R] [--profile] [--profile-text] [--attn-sweep [--context L]] [--max-tokens T] [--max-pixels P] [--precision f32|mixed] [--mlx bench_mlx.json] [--dump-vision DIR] IMAGE...";

fn parse() -> Result<Args, String> {
    let mut a = Args {
        pages: 1,
        runs: 5,
        profile: false,
        profile_text: false,
        max_tokens: None,
        max_pixels: MAX_PIXELS,
        attn_sweep: false,
        context: None,
        precision: Precision::Mixed,
        mlx: None,
        dump_vision: None,
        images: vec![],
    };
    let mut it = std::env::args().skip(1);
    while let Some(s) = it.next() {
        match s.as_str() {
            "--pages" => a.pages = it.next().ok_or(USAGE)?.parse().map_err(|e| format!("{e}"))?,
            "--runs" => a.runs = it.next().ok_or(USAGE)?.parse().map_err(|e| format!("{e}"))?,
            "--profile" => a.profile = true,
            "--profile-text" => a.profile_text = true,
            "--max-tokens" => a.max_tokens = Some(it.next().ok_or(USAGE)?.parse().map_err(|e| format!("{e}"))?),
            "--max-pixels" => a.max_pixels = it.next().ok_or(USAGE)?.parse().map_err(|e| format!("{e}"))?,
            "--attn-sweep" => a.attn_sweep = true,
            "--context" => a.context = Some(it.next().ok_or(USAGE)?.parse().map_err(|e| format!("{e}"))?),
            "--precision" => {
                a.precision = match it.next().as_deref() {
                    Some("f32") => Precision::F32,
                    Some("mixed") => Precision::Mixed,
                    _ => return Err(USAGE.into()),
                }
            }
            "--mlx" => a.mlx = Some(it.next().ok_or(USAGE)?),
            "--dump-vision" => a.dump_vision = Some(it.next().ok_or(USAGE)?),
            _ => a.images.push(s),
        }
    }
    if a.images.is_empty() {
        return Err(USAGE.into());
    }
    if a.runs == 0 || a.pages == 0 {
        return Err("--runs and --pages must be at least 1".into());
    }
    Ok(a)
}

/// Positions per decode slot for prompts of `l` tokens: `l + max_tokens + 1`
/// (a job with that token limit), `l + 1024` without a limit.
fn slot_cap(l: usize, max_tokens: Option<usize>) -> Result<usize, String> {
    max_tokens
        .map_or(Some(1024), |t| t.checked_add(1))
        .and_then(|extra| l.checked_add(extra))
        .ok_or_else(|| format!("--max-tokens {max_tokens:?} with {l} prompt positions overflows the slot size"))
}

fn min_max(v: &[f64]) -> (f64, f64) {
    v.iter().fold((f64::INFINITY, 0f64), |(lo, hi), &x| (lo.min(x), hi.max(x)))
}

fn main() -> Result<(), String> {
    let args = parse()?;
    let t0 = Instant::now();
    let mut m = Model::load(&ovis_engine::default_model_dir())?;
    let load_s = t0.elapsed().as_secs_f64();
    m.vision.precision = args.precision;
    let files: Vec<Vec<u8>> = args.images.iter().map(|p| std::fs::read(p).map_err(|e| format!("{p}: {e}"))).collect::<Result<_, _>>()?;
    let pages: Vec<&[u8]> = (0..args.pages).map(|i| files[i % files.len()].as_slice()).collect();

    let first = Rgb8::decode(pages[0])?;
    // As the engine sizes a job: a `--max-pixels` it would refuse is refused.
    let grid = Grid::checked(first.height, first.width, MIN_PIXELS, args.max_pixels)?;
    let ids = prompt::ids(grid.tokens());
    if args.attn_sweep {
        return attn_sweep(&mut m, args.context.unwrap_or(ids.len()), args.runs, args.max_tokens);
    }
    let vb = m.vision.batch(&m.gpu, grid, args.pages)?;
    println!(
        "device {} | {} page(s) {}x{} -> grid {}x{} = {} patches, {} image tokens, prompt {} tokens | load {:.3}s | precision {:?}",
        m.gpu.device_name(),
        args.pages,
        first.width,
        first.height,
        grid.height,
        grid.width,
        grid.patches(),
        grid.tokens(),
        ids.len(),
        load_s,
        args.precision
    );

    let mut pixels = vec![0f32; args.pages * grid.patches() * PATCH_DIM];
    let mut rows: Vec<[f64; 7]> = Vec::new();
    for run in 0..=args.runs {
        // Decode + preprocess all pages in parallel (one thread per page, capped by cores).
        let t = Instant::now();
        let decoded: Vec<Rgb8> = std::thread::scope(|s| {
            let hs: Vec<_> = pages.iter().map(|b| s.spawn(move || Rgb8::decode(b))).collect();
            hs.into_iter().map(|h| h.join().expect("decode thread")).collect::<Result<Vec<_>, _>>()
        })?;
        let decode_s = t.elapsed().as_secs_f64();
        let t = Instant::now();
        let per = grid.patches() * PATCH_DIM;
        std::thread::scope(|s| {
            for (img, out) in decoded.iter().zip(pixels.chunks_mut(per)) {
                s.spawn(move || preprocess::patchify(img, grid, out));
            }
        });
        let prep_s = t.elapsed().as_secs_f64();
        let t = Instant::now();
        let vt = m.vision.encode(&m.gpu, &m.weights, &vb, &pixels, None)?;
        let (_, emb_s) = m.vision.embed(&m.gpu, &m.weights, &vb, &ids, prompt::PREFIX.len())?;
        let wall_s = t.elapsed().as_secs_f64();
        if run > 0 {
            // Run 0 is warm-up (page faults on the mmapped weights, pipeline creation).
            rows.push([decode_s, prep_s, vt.patch_embed, vt.blocks, vt.merger, emb_s, wall_s]);
        }
    }
    if let Some(dir) = &args.dump_vision {
        // Visual tokens of each page, little-endian f32 [tokens][1024], named after the image.
        let toks = m.vision.read_tokens(&vb);
        let per = grid.tokens() * 1024;
        for (i, chunk) in toks.chunks(per).enumerate().take(args.images.len()) {
            let stem = std::path::Path::new(&args.images[i]).file_name().map(|s| s.to_string_lossy().replace('.', "_")).unwrap_or_default();
            let bytes: Vec<u8> = chunk.iter().flat_map(|v| v.to_le_bytes()).collect();
            let p = std::path::Path::new(dir).join(format!("{stem}.vision.f32"));
            std::fs::write(&p, bytes).map_err(|e| format!("{}: {e}", p.display()))?;
        }
    }
    let names =
        ["jpeg decode (CPU)", "resize+patchify (CPU)", "patch embed (GPU)", "12 ViT blocks (GPU)", "merger (GPU)", "embed tokens (GPU)", "vision+embed wall"];
    println!("\n{:28} {:>12} {:>12} {:>12}   (over {} runs, {} pages)", "phase", "min s", "max s", "min s/page", args.runs, args.pages);
    for (i, name) in names.iter().enumerate() {
        let col: Vec<f64> = rows.iter().map(|r| r[i]).collect();
        let (lo, hi) = min_max(&col);
        println!("{name:28} {lo:12.4} {hi:12.4} {:12.4}", lo / args.pages as f64);
    }
    if let Some(p) = &args.mlx {
        let s = std::fs::read_to_string(p).map_err(|e| format!("{p}: {e}"))?;
        let j: serde_json::Value = serde_json::from_str(&s).map_err(|e| e.to_string())?;
        println!("\nmlx-vlm baseline ({p}), per page, min over runs:");
        if let Some(pages) = j["pages"].as_object() {
            for (name, v) in pages {
                let g = |k: &str| v[k]["min"].as_f64().unwrap_or(f64::NAN);
                println!(
                    "  {name:18} decode {:.4}  preprocess {:.4}  vision {:.4}  embed {:.4}  prefill {:.4}  decode {:.4} ({} tok, {:.1} tok/s)",
                    g("jpeg_decode_s"),
                    g("preprocess_s"),
                    g("vision_s"),
                    g("embed_merge_s"),
                    g("prefill_s"),
                    g("decode_s"),
                    v["decode_tokens"],
                    v["decode_tok_per_s"].as_f64().unwrap_or(f64::NAN)
                );
            }
        }
    }
    if args.profile {
        // Min per op over `runs` repetitions: the GPU is shared with other
        // workloads, and the minimum is the least-contended sample.
        println!("\none ViT block, GPU s per op ({} pages, min of {} runs):", args.pages, args.runs);
        let mut prof = m.vision.profile_block(&m.gpu, &m.weights, &vb)?;
        for _ in 1..args.runs {
            for (slot, (_, s)) in prof.iter_mut().zip(m.vision.profile_block(&m.gpu, &m.weights, &vb)?) {
                slot.1 = slot.1.min(s);
            }
        }
        let total: f64 = prof.iter().map(|(_, s)| s).sum();
        for (name, s) in prof {
            println!("  {name:16} {s:9.4}  {:5.1}%", 100.0 * s / total);
        }
    }
    if args.profile_text {
        profile_text(&mut m, &vb, &ids, grid, args.runs, args.max_tokens)?;
    }
    Ok(())
}

/// Text prefill per-op profile (layers 0 and 3) on the encoded pages, then
/// decode step time per batch size, on slots of `prompt + max_tokens + 1`
/// positions (`prompt + 1024` without a limit). Min over `runs`.
fn profile_text(m: &mut Model, vb: &ovis_engine::vision::VisionBatch, ids: &[i32], grid: Grid, runs: usize, max_tokens: Option<usize>) -> Result<(), String> {
    use ovis_engine::text::{RowInit, Slots};
    let (pos, _) = prompt::mrope_positions(grid.height / 2, grid.width / 2);
    let l = ids.len();
    let pages = vb.pages();
    let pb = m.text.prefill_buf(&m.gpu, pages, &pos.concat())?;
    let rows_max = 16;
    let slots = Slots::new(&m.gpu, rows_max.max(pages), slot_cap(l, max_tokens)?)?;
    let mut whole = f64::INFINITY;
    for _ in 0..runs {
        m.vision.embed_to(&m.gpu, &m.weights, vb, ids, prompt::PREFIX.len(), &pb.h)?;
        let slot_ids: Vec<usize> = (0..pages).collect();
        let (_, s) = m.text.prefill(&m.gpu, &m.weights, &pb, &slots, &slot_ids, None)?;
        whole = whole.min(s);
    }
    println!("\ntext prefill, {} page(s) x {l} rows: {whole:.4} s GPU ({:.4} s/page), min of {runs}", pages, whole / pages as f64);
    for li in [0usize, 3] {
        let mut prof = m.text.profile_prefill_layer(&m.gpu, &m.weights, &pb, &slots, li)?;
        for _ in 1..runs {
            for (slot, (_, s)) in prof.iter_mut().zip(m.text.profile_prefill_layer(&m.gpu, &m.weights, &pb, &slots, li)?) {
                slot.1 = slot.1.min(s);
            }
        }
        println!("prefill layer {li} ops (GPU s, min of {runs}):");
        for (name, s) in prof {
            println!("  {name:22} {s:9.5}");
        }
    }
    let db = m.text.decode_buf(&m.gpu, rows_max, slots.cap())?;
    println!("decode step (GPU s, min of {runs}), context {l}, slots of {} positions; separate vs paired products, interleaved runs:", slots.cap());
    for b in [1usize, 2, 4, 8, 16] {
        let rows: Vec<RowInit> = (0..b).map(|s| RowInit { slot: s, first: 0, len: l, pos: 300, max_tokens: 2, repeat_span: 0 }).collect();
        let mut best = [f64::INFINITY; 2];
        for _ in 0..runs {
            for (fused, slot) in best.iter_mut().enumerate() {
                m.text.fused_decode = fused == 1;
                *slot = slot.min(m.text.profile_decode_step(&m.gpu, &m.weights, &slots, &db, &rows)?);
            }
        }
        println!(
            "  B={b:2}  separate {:.5} s/step | paired {:.5} s/step  {:.5} s/row-token  {:.0} tok/s",
            best[0],
            best[1],
            best[1] / b as f64,
            b as f64 / best[1]
        );
    }
    m.text.fused_decode = true;
    for b in [1usize, 2, 4, 8, 16] {
        let rows: Vec<RowInit> = (0..b).map(|s| RowInit { slot: s, first: 0, len: l, pos: 300, max_tokens: 2, repeat_span: 0 }).collect();
        let mut prof = m.text.profile_decode_ops(&m.gpu, &m.weights, &slots, &db, &rows, 20)?;
        for _ in 1..runs {
            for (slot, (_, s)) in prof.iter_mut().zip(m.text.profile_decode_ops(&m.gpu, &m.weights, &slots, &db, &rows, 20)?) {
                slot.1 = slot.1.min(s);
            }
        }
        println!("decode ops, B={b} (GPU ms per op, 20 back-to-back reps, min of {runs}):");
        for (name, s) in prof {
            println!("  {name:22} {:8.4}", s * 1e3);
        }
    }
    Ok(())
}

/// Decode step and attention dispatch time at 1..=16 rows of `l` cached
/// positions, on slots of `l + max_tokens + 1` (or `l + 1024`), for six
/// attention configurations (dispatch width, kernel; `live auto` is the
/// engine's default), interleaved run by run; min of `runs`. The slots hold
/// no prefilled state (timing only: same work per key).
fn attn_sweep(m: &mut Model, l: usize, runs: usize, max_tokens: Option<usize>) -> Result<(), String> {
    use ovis_engine::text::{AttnKernel, RowInit, Slots};
    let slots = Slots::new(&m.gpu, 16, slot_cap(l, max_tokens)?)?;
    let db = m.text.decode_buf(&m.gpu, 16, slots.cap())?;
    let configs = [
        ("cap plain", true, AttnKernel::Plain),
        ("live plain", false, AttnKernel::Plain),
        ("live pipe2", false, AttnKernel::Pipe2),
        ("live pipe4", false, AttnKernel::Pipe4),
        ("live auto", false, AttnKernel::Auto),
        ("cap auto", true, AttnKernel::Auto),
    ];
    println!("attention sweep: context {l}, slots of {} positions, min of {runs} (ms)", slots.cap());
    print!("rows");
    for (name, ..) in &configs {
        print!(" | step {name:>10}");
    }
    for (name, ..) in &configs {
        print!(" | attn {name:>10}");
    }
    println!();
    for b in 1..=16usize {
        let rows: Vec<RowInit> = (0..b).map(|s| RowInit { slot: s, first: 0, len: l, pos: 300, max_tokens: 2, repeat_span: 0 }).collect();
        let mut step = [f64::INFINITY; 6];
        let mut attn = [f64::INFINITY; 6];
        for _ in 0..runs {
            for (i, &(_, cap_width, kernel)) in configs.iter().enumerate() {
                m.text.attn_cap_width = cap_width;
                m.text.attn_kernel = kernel;
                step[i] = step[i].min(m.text.profile_decode_step(&m.gpu, &m.weights, &slots, &db, &rows)?);
                attn[i] = attn[i].min(m.text.profile_decode_attn(&m.gpu, &slots, &db, &rows, 20)?);
            }
        }
        print!("{b:4}");
        for s in step {
            print!(" | {:15.4}", s * 1e3);
        }
        for s in attn {
            print!(" | {:15.4}", s * 1e3);
        }
        println!();
    }
    Ok(())
}
