//! Per-phase timings of the engine slice (preprocess, vision encoder, visual
//! embedding) next to the mlx-vlm baseline.
//!
//! Usage: bench [--pages N] [--runs R] [--profile] [--mlx bench_mlx.json] IMAGE...
//! Pages cycle through the given images; all must resize to one grid.

use std::time::Instant;

use ovis_engine::preprocess::{self, Grid, MAX_PIXELS, MIN_PIXELS, PATCH_DIM, Rgb8};
use ovis_engine::vision::Precision;
use ovis_engine::{Model, prompt};

struct Args {
    pages: usize,
    runs: usize,
    profile: bool,
    precision: Precision,
    mlx: Option<String>,
    dump_vision: Option<String>,
    images: Vec<String>,
}

const USAGE: &str = "usage: bench [--pages N] [--runs R] [--profile] [--precision f32|mixed] [--mlx bench_mlx.json] [--dump-vision DIR] IMAGE...";

fn parse() -> Result<Args, String> {
    let mut a = Args { pages: 1, runs: 5, profile: false, precision: Precision::Mixed, mlx: None, dump_vision: None, images: vec![] };
    let mut it = std::env::args().skip(1);
    while let Some(s) = it.next() {
        match s.as_str() {
            "--pages" => a.pages = it.next().ok_or(USAGE)?.parse().map_err(|e| format!("{e}"))?,
            "--runs" => a.runs = it.next().ok_or(USAGE)?.parse().map_err(|e| format!("{e}"))?,
            "--profile" => a.profile = true,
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
    Ok(a)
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
    let grid = Grid::for_image(first.height, first.width, MIN_PIXELS, MAX_PIXELS);
    let vb = m.vision.batch(&m.gpu, grid, args.pages);
    let ids = prompt::ids(grid.tokens());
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
    Ok(())
}
