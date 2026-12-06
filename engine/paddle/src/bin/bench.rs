//! Per-phase timings of the Rust engine next to the mlx-vlm baseline.
//!
//! Usage:
//!   bench refs [REF_DIR] [--reps N]
//!       the reference crops (synthetic PNGs listed in REF_DIR/index.json), one batch
//!   bench page PAGE.ppm LAYOUT.txt [--lines | --whole] [--reps N]
//!       block crops of a page (line boxes grouped like ref/bench_mlx.py), one
//!       batch; --lines: one crop per line box; --whole: the page as one crop
//!   common options: --pages N (the crops N times in one batch),
//!       --max-new N (default 512), --vision-only
//!   bench gemm [M]: the vision GEMM shapes alone
//! Set PADDLE_PROFILE=1 for a per-kernel GPU-time breakdown (slower overall).

use paddle_engine::preprocess::{Patches, Rgb, load_png, load_ppm, preprocess};
use paddle_engine::{Engine, default_model_dir};
use std::path::PathBuf;
use std::time::Instant;

/// mlx-vlm 0.8.3 / MLX 0.32.5 baseline on this machine (ref/bench_mlx.py, min of 5),
/// page = 12 block crops of the test letter, 14528 patches, 404 new tokens.
const MLX_BLOCKS: &[(&str, f64)] = &[
    ("preprocess", 0.0672),
    ("vision encoder", 1.7895),
    ("projector", 0.0260),
    ("prefill", 0.3517),
    ("decode", 1.0328),
    ("total", 3.2983),
];

fn group_blocks(lines: &[[i64; 4]], gap: i64, xslack: i64) -> Vec<[i64; 4]> {
    let n = lines.len();
    let mut parent: Vec<usize> = (0..n).collect();
    fn find(p: &mut [usize], mut i: usize) -> usize {
        while p[i] != i {
            p[i] = p[p[i]];
            i = p[i];
        }
        i
    }
    for i in 0..n {
        for j in i + 1..n {
            let ([xi, yi, wi, hi], [xj, yj, wj, hj]) = (lines[i], lines[j]);
            let vgap = yi.max(yj) - (yi + hi).min(yj + hj);
            let hover = (xi + wi).min(xj + wj) - xi.max(xj);
            if vgap <= gap && hover >= -xslack {
                let (a, b) = (find(&mut parent, i), find(&mut parent, j));
                parent[a] = b;
            }
        }
    }
    let mut groups: std::collections::BTreeMap<usize, [i64; 4]> = Default::default();
    for (i, l) in lines.iter().enumerate() {
        let r = find(&mut parent, i);
        let e = groups.entry(r).or_insert([i64::MAX, i64::MAX, i64::MIN, i64::MIN]);
        e[0] = e[0].min(l[0]);
        e[1] = e[1].min(l[1]);
        e[2] = e[2].max(l[0] + l[2]);
        e[3] = e[3].max(l[1] + l[3]);
    }
    let mut v: Vec<[i64; 4]> = groups.values().map(|e| [e[0], e[1], e[2] - e[0], e[3] - e[1]]).collect();
    v.sort_by_key(|b| (b[1], b[0]));
    v
}

fn page_crops(page: &Rgb, layout: &str, lines_only: bool) -> Vec<Rgb> {
    let text = std::fs::read_to_string(layout).expect("layout file");
    let rows: Vec<Vec<i64>> = text
        .lines()
        .filter(|l| !l.trim().is_empty() && !l.starts_with('#'))
        .map(|l| l.split_whitespace().map(|x| x.parse().expect("number")).collect())
        .collect();
    let boxes: Vec<[i64; 4]> = rows[1..].iter().map(|r| [r[0], r[1], r[2], r[3]]).collect();
    let rects = if lines_only { boxes } else { group_blocks(&boxes, 40, 60) };
    let pad = 10;
    rects
        .iter()
        .map(|&[x, y, w, h]| {
            let (x0, y0) = ((x - pad).max(0) as usize, (y - pad).max(0) as usize);
            let (x1, y1) = (((x + w + pad) as usize).min(page.width), ((y + h + pad) as usize).min(page.height));
            page.crop(x0, y0, x1 - x0, y1 - y0)
        })
        .collect()
}

/// `bench gemm [M]`: each vision GEMM shape alone, one command buffer per run,
/// min GPU time of 30 runs (robust to other GPU users, which time-slice
/// between command buffers).
fn gemm_micro(eng: &Engine, args: &[String]) -> Result<(), Box<dyn std::error::Error>> {
    use paddle_engine::vision::{Act, gemm};
    let m: usize = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(4096);
    let w = &eng.weights;
    let shapes = [
        ("qkv q8", w.lin("visual.layers.0.self_attn.qkv")?),
        ("out q8", w.lin("visual.layers.0.self_attn.out_proj")?),
        ("fc1 q8", w.lin("visual.layers.0.mlp.fc1")?),
        ("fc2 bf16", w.lin("visual.layers.0.mlp.fc2")?),
    ];
    let x = eng.gpu.buffer(m * 4608 * 2)?;
    let y = eng.gpu.buffer(m * 4608 * 2)?;
    for (name, lin) in shapes {
        let mut best = f64::INFINITY;
        for _ in 0..30 {
            let b = eng.gpu.begin()?;
            gemm(&b, w, lin, None, (&x, 0), (&y, 0), None, m, Act::None, true)?;
            best = best.min(b.finish()?);
        }
        let flops = 2.0 * m as f64 * lin.out() as f64 * lin.inp() as f64;
        println!("{name:9} M={m} N={} K={}: {:.3} ms  {:.2} TFLOP/s", lin.out(), lin.inp(), best * 1e3, flops / best / 1e12);
    }
    Ok(())
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().collect();
    let reps =
        args.iter().position(|a| a == "--reps").and_then(|i| args.get(i + 1)).and_then(|s| s.parse().ok()).unwrap_or(5usize);
    let t0 = Instant::now();
    let eng = Engine::load(&default_model_dir())?;
    let load_s = t0.elapsed().as_secs_f64();
    if args.get(1).map(String::as_str) == Some("gemm") {
        return gemm_micro(&eng, &args);
    }
    let images: Vec<Rgb> = match args.get(1).map(String::as_str) {
        Some("refs") => {
            let dir = args
                .get(2)
                .filter(|a| !a.starts_with("--"))
                .map(PathBuf::from)
                .unwrap_or_else(|| std::env::temp_dir().join("engine-paddle/refdump"));
            let refs = paddle_engine::reference::RefSet::load(&dir)?;
            refs.inputs.iter().map(|r| load_png(&r.image)).collect::<Result<_, _>>()?
        }
        Some("page") => {
            let page = load_ppm(std::path::Path::new(args.get(2).ok_or("page path")?))?;
            if args.iter().any(|a| a == "--whole") {
                vec![page]
            } else {
                page_crops(&page, args.get(3).ok_or("layout path")?, args.iter().any(|a| a == "--lines"))
            }
        }
        _ => {
            eprintln!("usage: bench refs [DIR] | bench page PAGE.ppm LAYOUT.txt [--lines] [--reps N]");
            std::process::exit(2);
        }
    };
    println!("engine load {load_s:.3} s (mmap + Metal compile + tables)");
    let max_new: usize =
        args.iter().position(|a| a == "--max-new").and_then(|i| args.get(i + 1)).and_then(|s| s.parse().ok()).unwrap_or(512);
    let vision_only = args.iter().any(|a| a == "--vision-only");
    // --pages N: the same crops N times in one batch (a stand-in for N pages
    // processed together; per-page figures are the batch time / N).
    let copies: usize =
        args.iter().position(|a| a == "--pages").and_then(|i| args.get(i + 1)).and_then(|s| s.parse().ok()).unwrap_or(1);
    let images: Vec<Rgb> = (0..copies).flat_map(|_| images.iter().cloned()).collect();
    if copies > 1 {
        println!("{copies} copies of the crops in one batch");
    }
    let mut pre_t = Vec::new();
    let mut vis_wall = Vec::new();
    let mut vis_gpu = Vec::new();
    let mut pre_gpu = Vec::new();
    let mut dec_gpu = Vec::new();
    let mut total_wall = Vec::new();
    let mut patches_total = 0;
    let mut new_tokens = 0;
    let mut steps = 0;
    for _ in 0..reps + 1 {
        let t0 = Instant::now();
        let t = Instant::now();
        let crops: Vec<Patches> = images.iter().map(|im| preprocess(im, &eng.cfg.pre)).collect();
        pre_t.push(t.elapsed().as_secs_f64());
        patches_total = crops.iter().map(|c| c.grid.patches()).sum();
        let t = Instant::now();
        let out = eng.encode_images(&crops, None)?;
        vis_wall.push(t.elapsed().as_secs_f64());
        vis_gpu.push(out.gpu_seconds);
        if !vision_only {
            let grids: Vec<_> = crops.iter().map(|c| c.grid).collect();
            let g = eng.text.generate(&eng.gpu, &eng.weights, &grids, &out.tokens, max_new, false)?;
            pre_gpu.push(g.prefill_gpu_s);
            dec_gpu.push(g.decode_gpu_s);
            new_tokens = g.tokens.iter().map(Vec::len).sum();
            steps = g.decode_steps;
        }
        total_wall.push(t0.elapsed().as_secs_f64());
    }
    // Drop the warm-up run.
    let stat = |v: &[f64]| {
        let v = &v[1..];
        let min = v.iter().copied().fold(f64::INFINITY, f64::min);
        let max = v.iter().copied().fold(0.0, f64::max);
        let mean = v.iter().sum::<f64>() / v.len() as f64;
        format!("min {min:.4} mean {mean:.4} max {max:.4}")
    };
    println!("{} crops, {patches_total} patches, {} image tokens", images.len(), patches_total / 4);
    println!("preprocess (CPU, 1 thread)    {}", stat(&pre_t));
    println!("vision+projector wall         {}", stat(&vis_wall));
    println!("vision+projector GPU          {}", stat(&vis_gpu));
    if !vision_only {
        println!("text prefill GPU              {}", stat(&pre_gpu));
        println!("text decode GPU               {}", stat(&dec_gpu));
        println!("  {new_tokens} new tokens over {steps} batched decode steps");
        println!("total wall (pre+vision+text)  {}", stat(&total_wall));
    }
    let prof = eng.gpu.take_profile();
    if !prof.is_empty() {
        let tot: f64 = prof.iter().map(|p| p.1).sum();
        println!("per-kernel GPU time over all runs (profile mode):");
        for (k, t, n) in prof {
            println!("  {k:16} {t:8.4} s  {:5.1}%  {n} dispatches", 100.0 * t / tot);
        }
    }
    let blocks_case =
        args.get(1).map(String::as_str) == Some("page") && !args.iter().any(|a| a == "--lines" || a == "--whole") && copies == 1;
    if blocks_case {
        println!("mlx-vlm baseline, same 12 crops, sequential (min of 5):");
        for (k, v) in MLX_BLOCKS {
            println!("  {k:16} {v:.4} s");
        }
    }
    Ok(())
}
