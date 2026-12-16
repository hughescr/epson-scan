//! Per-phase timings of the Rust engine next to the mlx-vlm baseline.
//!
//! Usage:
//!   bench refs [REF_DIR] [--reps N]
//!       the reference crops (synthetic PNGs listed in REF_DIR/index.json), one batch
//!   bench page PAGE.ppm LAYOUT.txt [--lines | --whole] [--reps N]
//!       block crops of a page (line boxes grouped like ref/bench_mlx.py), one
//!       batch; --lines: one crop per line box; --whole: the page as one crop
//!   common options: --pages N (the crops N times in one batch),
//!       --max-new N (default 512), --vision-only, --scale X (cap each crop
//!       at X^2 of its pixels, as ReadOptions::pixel_scale), --serial,
//!       --unfused, --reserve N (KV slots reserved per crop, default max-new)
//!   bench gemm [M]: the vision GEMM shapes alone
//!   bench qmv [M]: the decode GEMV kernel variants on each decoder shape,
//!       checked bitwise against the one-output-per-simdgroup kernel
//!   bench layout LAYOUT.txt: the grouped blocks of a layout file
//!   bench decode-diff IMAGE PILLOW.rgb: this engine's image decode against
//!       Pillow's RGB bytes
//! Profiling (see src/profile.rs): PADDLE_PROFILE=cb records the
//! command-buffer timeline; PADDLE_PROFILE=1 also times every dispatch in its
//! own pass. The report is per page (per copy of the crops), warm-up
//! excluded; PADDLE_PROFILE_TRACE=FILE writes the raw timeline as CSV.

use paddle_engine::preprocess::{Patches, Rgb, load_png, load_ppm, preprocess};
use paddle_engine::text::{DecodeOpts, SeqSpec};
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

/// `bench qmv [M]`: each decode GEMV shape with M rows, 50 dispatches in one
/// command buffer (min of 10), as time per dispatch and weight GB/s.
fn qmv_micro(eng: &Engine, args: &[String]) -> Result<(), Box<dyn std::error::Error>> {
    let m: usize = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(8);
    let w = &eng.weights;
    let p = "language_model.model.layers.0";
    let shapes = [
        ("q", w.lin(&format!("{p}.self_attn.q_proj"))?),
        ("k", w.lin(&format!("{p}.self_attn.k_proj"))?),
        ("o", w.lin(&format!("{p}.self_attn.o_proj"))?),
        ("gate", w.lin(&format!("{p}.mlp.gate_proj"))?),
        ("down", w.lin(&format!("{p}.mlp.down_proj"))?),
        ("lm_head", w.lin("language_model.lm_head")?),
    ];
    use paddle_engine::text::QmvKind;
    // Pseudo-random bf16 inputs in about [-2, 2] (x) and a residual.
    let mut seed = 0x9e37_79b9_u32;
    let mut rnd = |n: usize| -> Vec<u16> {
        (0..n)
            .map(|_| {
                seed ^= seed << 13;
                seed ^= seed >> 17;
                seed ^= seed << 5;
                paddle_engine::num::f32_to_bf16((seed as f32 / u32::MAX as f32) * 4.0 - 2.0)
            })
            .collect()
    };
    let x = eng.gpu.buffer_from(&rnd(m * 4096))?;
    let res = eng.gpu.buffer_from(&rnd(m * 103424))?;
    let y = eng.gpu.buffer(m * 103424 * 2)?;
    let kinds = [
        QmvKind::Rows,
        QmvKind::Batched(1, 8),
        QmvKind::Batched(2, 8),
        QmvKind::Batched(4, 8),
        QmvKind::Batched(4, 4),
        QmvKind::Batched(2, 16),
    ];
    for (name, lin) in shapes {
        let n = lin.out();
        let mut reference: Option<Vec<u16>> = None;
        for kind in kinds {
            if let QmvKind::Batched(r, _) = kind
                && n % (8 * r) != 0
            {
                continue;
            }
            // Bitwise check against the Rows kernel (with a residual).
            let b = eng.gpu.begin()?;
            eng.text.qmv_with(&b, w, lin, &x, &y, Some(&res), m, kind);
            b.finish()?;
            let got: Vec<u16> = paddle_engine::sys::read_buf(&y, 0, m * n);
            let same = match &reference {
                None => {
                    reference = Some(got);
                    true
                }
                Some(r) => *r == got,
            };
            let mut best = f64::INFINITY;
            let reps = 50;
            for _ in 0..10 {
                let b = eng.gpu.begin()?;
                for _ in 0..reps {
                    eng.text.qmv_with(&b, w, lin, &x, &y, None, m, kind);
                }
                best = best.min(b.finish()? / reps as f64);
            }
            let bytes = (n * lin.inp()) as f64 * (1.0 + 4.0 / 64.0);
            println!(
                "{name:8} M={m} N={n:6} K={} {kind:?}: {:8.1} us  {:6.1} GB/s  bit-identical {same}",
                lin.inp(),
                best * 1e6,
                bytes / best / 1e9
            );
        }
    }
    Ok(())
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().collect();
    if args.get(1).map(String::as_str) == Some("layout") {
        // layout LAYOUT.txt: blocks as grouped for the benchmarks, one line
        // per block `B x y w h` (crop rectangle, 10 px padding included)
        // followed by its line boxes `L x y w h` relative to the crop.
        let text = std::fs::read_to_string(args.get(2).ok_or("layout path")?)?;
        let rows: Vec<Vec<i64>> = text
            .lines()
            .filter(|l| !l.trim().is_empty() && !l.starts_with('#'))
            .map(|l| l.split_whitespace().map(|x| x.parse().expect("number")).collect())
            .collect();
        let (pw, ph) = (rows[0][0], rows[0][1]);
        let boxes: Vec<[i64; 4]> = rows[1..].iter().map(|r| [r[0], r[1], r[2], r[3]]).collect();
        for [x, y, w, h] in group_blocks(&boxes, 40, 60) {
            let (x0, y0) = ((x - 10).max(0), (y - 10).max(0));
            let (x1, y1) = ((x + w + 10).min(pw), (y + h + 10).min(ph));
            println!("B {x0} {y0} {} {}", x1 - x0, y1 - y0);
            for &[lx, ly, lw, lh] in &boxes {
                if lx >= x && ly >= y && lx + lw <= x + w && ly + lh <= y + h {
                    println!("L {} {} {lw} {lh}", lx - x0, ly - y0);
                }
            }
        }
        return Ok(());
    }
    let reps =
        args.iter().position(|a| a == "--reps").and_then(|i| args.get(i + 1)).and_then(|s| s.parse().ok()).unwrap_or(5usize);
    let t0 = Instant::now();
    let eng = Engine::load(&default_model_dir())?;
    let load_s = t0.elapsed().as_secs_f64();
    if args.get(1).map(String::as_str) == Some("gemm") {
        return gemm_micro(&eng, &args);
    }
    if args.get(1).map(String::as_str) == Some("qmv") {
        return qmv_micro(&eng, &args);
    }
    if args.get(1).map(String::as_str) == Some("decode-diff") {
        // decode-diff IMAGE PILLOW.rgb: our decode vs Pillow's RGB bytes.
        let ours = paddle_engine::preprocess::decode_image(&std::fs::read(args.get(2).ok_or("image")?)?)?;
        let theirs = std::fs::read(args.get(3).ok_or("pillow rgb")?)?;
        if theirs.len() != ours.data.len() {
            return Err(format!("size mismatch {} vs {}", ours.data.len(), theirs.len()).into());
        }
        let mut hist = [0usize; 256];
        let mut sum = 0u64;
        for (a, b) in ours.data.iter().zip(&theirs) {
            let d = a.abs_diff(*b);
            hist[usize::from(d)] += 1;
            sum += u64::from(d);
        }
        let n = theirs.len();
        let max = hist.iter().rposition(|&c| c > 0).unwrap_or(0);
        println!(
            "{}x{}: {} of {n} samples differ, max |diff| {max}, mean |diff| {:.4}, |diff|=1: {}, 2: {}, >2: {}",
            ours.width,
            ours.height,
            n - hist[0],
            sum as f64 / n as f64,
            hist[1],
            hist[2],
            hist[3..].iter().sum::<usize>()
        );
        // The same comparison after the model's resize and bf16 normalisation.
        let pil = Rgb { width: ours.width, height: ours.height, data: theirs };
        let (a, b) = (preprocess(&ours, &eng.cfg.pre)?, preprocess(&pil, &eng.cfg.pre)?);
        let diff = a.data.iter().zip(&b.data).filter(|(x, y)| x != y).count();
        println!("  model input (bf16 patches): {diff} of {} values differ", a.data.len());
        return Ok(());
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
    // --serial: decode steps on a serial encoder; --unfused: lm_head then a
    // separate argmax; --reserve N: KV slots reserved per crop (default max-new).
    let dopts = DecodeOpts {
        cap: max_new,
        concurrent: !args.iter().any(|a| a == "--serial"),
        fused_head: !args.iter().any(|a| a == "--unfused"),
    };
    let reserve: usize =
        args.iter().position(|a| a == "--reserve").and_then(|i| args.get(i + 1)).and_then(|s| s.parse().ok()).unwrap_or(max_new);
    // --pages N: the same crops N times in one batch (a stand-in for N pages
    // processed together; per-page figures are the batch time / N).
    let copies: usize =
        args.iter().position(|a| a == "--pages").and_then(|i| args.get(i + 1)).and_then(|s| s.parse().ok()).unwrap_or(1);
    let images: Vec<Rgb> = (0..copies).flat_map(|_| images.iter().cloned()).collect();
    if copies > 1 {
        println!("{copies} copies of the crops in one batch");
    }
    // --scale X: cap each crop at X^2 of its own pixels (as ReadOptions::pixel_scale).
    let scale: Option<f64> = args.iter().position(|a| a == "--scale").and_then(|i| args.get(i + 1)).and_then(|s| s.parse().ok());
    let pre_for = |im: &Rgb| {
        let mut p = eng.cfg.pre.clone();
        if let Some(s) = scale {
            p.max_pixels = p.max_pixels.min((im.width as f64 * im.height as f64 * s * s).round() as usize).max(1);
        }
        p
    };
    let mut pre_t = Vec::new();
    let mut vis_wall = Vec::new();
    let mut vis_gpu = Vec::new();
    let mut pre_gpu = Vec::new();
    let mut dec_gpu = Vec::new();
    let mut total_wall = Vec::new();
    let mut patches_total = 0;
    let mut patches_each: Vec<usize> = Vec::new();
    let mut new_tokens = 0;
    let mut steps = 0;
    let mut digests = Vec::new();
    let mut prof_runs = Vec::new();
    let trace_path = std::env::var_os("PADDLE_PROFILE_TRACE");
    let mut trace = String::from(paddle_engine::profile::TRACE_HEADER);
    trace.push('\n');
    for run in 0..reps + 1 {
        let t0 = Instant::now();
        let t = Instant::now();
        let crops: Vec<Patches> = images.iter().map(|im| preprocess(im, &pre_for(im))).collect::<Result<_, _>>()?;
        pre_t.push(t.elapsed().as_secs_f64());
        patches_each = crops.iter().map(|c| c.grid.patches()).collect();
        patches_total = patches_each.iter().sum();
        let t = Instant::now();
        let out = eng.encode_images(&crops, None)?;
        vis_wall.push(t.elapsed().as_secs_f64());
        vis_gpu.push(out.gpu_seconds);
        if !vision_only {
            let specs: Vec<_> = crops.iter().map(|c| SeqSpec { grid: c.grid, reserve }).collect();
            let g = eng.text.generate(&eng.gpu, &eng.weights, &specs, &out.tokens, &dopts, false)?;
            pre_gpu.push(g.prefill_gpu_s);
            dec_gpu.push(g.decode_gpu_s);
            new_tokens = g.tokens.iter().map(Vec::len).sum();
            steps = g.decode_steps;
            // FNV-1a over every sequence's tokens: equal digests = equal output.
            let mut h = 0xcbf2_9ce4_8422_2325_u64;
            for t in g.tokens.iter().flat_map(|s| s.iter().chain(std::iter::once(&u32::MAX))) {
                for b in t.to_le_bytes() {
                    h = (h ^ u64::from(b)).wrapping_mul(0x100_0000_01b3);
                }
            }
            digests.push(h);
        }
        total_wall.push(t0.elapsed().as_secs_f64());
        if let Some(rec) = eng.gpu.take_profile()
            && run > 0
        {
            if trace_path.is_some() {
                trace.push_str(&rec.trace_csv(run));
            }
            prof_runs.push(rec.summarize());
        }
    }
    // Drop the warm-up run.
    let stat = |v: &[f64]| {
        let mut v = v[1..].to_vec();
        v.sort_by(f64::total_cmp);
        let med = if v.len() % 2 == 1 { v[v.len() / 2] } else { 0.5 * (v[v.len() / 2 - 1] + v[v.len() / 2]) };
        format!("min {:.4} median {med:.4} max {:.4}", v[0], v[v.len() - 1])
    };
    println!("{} crops, {patches_total} patches, {} image tokens", images.len(), patches_total / 4);
    println!("patches per crop {patches_each:?}");
    println!("preprocess (CPU, 1 thread)    {}", stat(&pre_t));
    println!("vision+projector wall         {}", stat(&vis_wall));
    println!("vision+projector GPU          {}", stat(&vis_gpu));
    if !vision_only {
        println!("text prefill GPU              {}", stat(&pre_gpu));
        println!("text decode GPU               {}", stat(&dec_gpu));
        println!("  {new_tokens} new tokens over {steps} batched decode steps");
        println!("total wall (pre+vision+text)  {}", stat(&total_wall));
        let same = digests.windows(2).all(|w| w[0] == w[1]);
        println!("token digest {:016x} (all runs equal: {same})", digests.last().copied().unwrap_or(0));
    }
    if let Some(level) = eng.gpu.profile_level() {
        print!("{}", paddle_engine::profile::report(&prof_runs, copies as f64, level));
        if let Some(p) = &trace_path {
            std::fs::write(p, &trace)?;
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
