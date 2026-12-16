//! Per-phase timings of the engine (preprocess, vision encoder, visual
//! embedding; with `--profile-text` also text prefill and decode) next to the
//! mlx-vlm baseline.
//!
//! Usage: bench [--pages N] [--runs R] [--profile] [--profile-text] [--attn-sweep [--context L]] [--max-tokens T] [--max-pixels P] [--precision f32|mixed] [--mlx bench_mlx.json] [--dump-vision DIR] IMAGE...
//! Pages cycle through the given images; all must resize to one grid
//! (`--max-pixels`, default the card's 2880^2).
//! `--max-tokens T` sizes the decode slots of `--profile-text` and
//! `--attn-sweep` as a job with that token limit would (prompt + T + 1
//! positions; default prompt + 1024).
//! `--attn-sweep` (no vision runs): decode step and attention time at 1..=16
//! rows of the page's prompt length (or `--context L` cached positions), for the attention dispatched over the
//! slot capacity with the plain kernel, and over the longest row with the
//! plain kernel and the pipelined ones (interleaved, min of `--runs`).
//!
//! `bench --spec-a0 [--max-pixels P] [--max-tokens T] [--reps N] [--settle S]
//! [--a0-out FILE] IMAGE` (developer only) times decode steps shaped as the
//! verify rounds of speculative decoding would be, built from the plain
//! decode kernels (timing only): the first image's prompt is prefilled into 16
//! slots of `prompt + T + 1` positions (T default 1024), then, interleaved
//! over `N` repetitions (default 20, at least 1): independent rows (R = 1..16, the
//! plain step), strips (P = 1..4 pages, R rows in all, each page's rows on
//! its own KV slot at consecutive positions, the DeltaNet dispatches on a
//! scratch slot per row), and strips of k + 1 rows per page (P = 1, 2;
//! k = 1..4) with k one-row DeltaNet dispatch pairs added per DeltaNet
//! layer. Prints a summary per configuration and writes every sample to
//! FILE (TSV). `S` seconds of idle (default 0) separate the prefills from
//! the timed steps.
//!
//! `bench --spec-a1 [--max-pixels P] [--max-tokens T] [--reps N] [--settle S]
//! [--a0-out FILE] IMAGE` (developer only) times exact verify rounds
//! (`Text::verify_round`) of P = 1, 2, 4 pages of width 1..5 on
//! slots holding the first image's prompt, each round alternately with its
//! per-position DeltaNet dispatches and with them merged into one dispatch
//! per layer (timing only, wrong values): the difference is what the
//! per-position dispatches cost. One warm-up repetition, then N.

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
    spec_a0: bool,
    spec_a1: bool,
    reps: usize,
    settle: u64,
    a0_out: Option<String>,
}

const USAGE: &str = "usage: bench [--pages N] [--runs R] [--profile] [--profile-text] [--attn-sweep [--context L]] [--max-tokens T] [--max-pixels P] [--precision f32|mixed] [--mlx bench_mlx.json] [--dump-vision DIR] IMAGE...\n       bench --spec-a0|--spec-a1 [--max-pixels P] [--max-tokens T] [--reps N] [--settle S] [--a0-out FILE] IMAGE";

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
        spec_a0: false,
        spec_a1: false,
        reps: 20,
        settle: 0,
        a0_out: None,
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
            "--spec-a0" => a.spec_a0 = true,
            "--spec-a1" => a.spec_a1 = true,
            "--reps" => a.reps = it.next().ok_or(USAGE)?.parse().map_err(|e| format!("{e}"))?,
            "--settle" => a.settle = it.next().ok_or(USAGE)?.parse().map_err(|e| format!("{e}"))?,
            "--a0-out" => a.a0_out = Some(it.next().ok_or(USAGE)?),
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
    if a.runs == 0 || a.pages == 0 || a.reps == 0 {
        return Err("--runs, --pages and --reps must be at least 1".into());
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
    if args.spec_a0 {
        return spec_a0(&m, &first, grid, &args);
    }
    if args.spec_a1 {
        return spec_a1(&m, &first, grid, &args);
    }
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

/// One step shape of the `--spec-a0` sweep.
struct A0Cfg {
    /// "indep" (rows on their own slots, the plain step), "strip", or
    /// "extra" (a strip plus one-row DeltaNet dispatch pairs).
    kind: &'static str,
    pages: usize,
    widest: usize,
    extra: usize,
    rows: Vec<[i32; 4]>,
    gdn: Option<Vec<[i32; 4]>>,
}

fn i(x: usize) -> i32 {
    i32::try_from(x).expect("small index")
}

/// `pages` pages of `rows` rows in all, widths as even as possible (the
/// first `rows % pages` pages one row more). Page `p`'s rows read and write
/// its KV slot `p` at positions `len..len + width`; row `r`'s DeltaNet
/// dispatches use slot `r`'s recurrent state (scratch), and the extra
/// dispatches slot `rows`.
fn a0_strip(pages: usize, rows: usize, extra: usize, len: usize, pos: i32) -> A0Cfg {
    let (mut t, mut g, mut widest) = (Vec::new(), Vec::new(), 0);
    for p in 0..pages {
        let w = rows / pages + usize::from(p < rows % pages);
        widest = widest.max(w);
        for j in 0..w {
            let r = i(t.len());
            t.push([i(p), i(len + j), pos + i(j), r]);
            g.push([r, i(len + j), pos + i(j), r]);
        }
    }
    if extra > 0 {
        let r = i(t.len());
        g.push([r, i(len), pos, r]);
    }
    A0Cfg { kind: if extra > 0 { "extra" } else { "strip" }, pages, widest, extra, rows: t, gdn: Some(g) }
}

fn a0_configs(len: usize, pos: i32) -> Vec<A0Cfg> {
    let mut v = Vec::new();
    for r in 1..=16 {
        let rows = (0..r).map(|j| [i(j), i(len), pos, i(j)]).collect();
        v.push(A0Cfg { kind: "indep", pages: r, widest: 1, extra: 0, rows, gdn: None });
    }
    for p in 1..=4 {
        for r in p..=(9 * p).min(16) {
            v.push(a0_strip(p, r, 0, len, pos));
        }
    }
    for p in [1, 2] {
        for k in 1..=4 {
            v.push(a0_strip(p, p * (k + 1), k, len, pos));
        }
    }
    v
}

fn median(v: &[f64]) -> f64 {
    let mut s = v.to_vec();
    s.sort_by(f64::total_cmp);
    let n = s.len();
    if n % 2 == 1 { s[n / 2] } else { 0.5 * (s[n / 2 - 1] + s[n / 2]) }
}

/// `--spec-a0`: decode steps shaped as speculative-decoding verify rounds
/// (see the module comment).
fn spec_a0(m: &Model, first: &Rgb8, grid: Grid, a: &Args) -> Result<(), String> {
    use ovis_engine::text::{ProfileStep, Slots};
    let ids = prompt::ids(grid.tokens());
    let l = ids.len();
    let (posid, delta) = prompt::mrope_positions(grid.height / 2, grid.width / 2);
    let pos = i(l) + delta;
    let vb = m.vision.batch(&m.gpu, grid, 1)?;
    let mut pixels = vec![0f32; grid.patches() * PATCH_DIM];
    preprocess::patchify(first, grid, &mut pixels);
    m.vision.encode(&m.gpu, &m.weights, &vb, &pixels, None)?;
    let pb = m.text.prefill_buf(&m.gpu, 1, &posid.concat())?;
    let nslots = 16;
    let slots = Slots::new(&m.gpu, nslots, slot_cap(l, a.max_tokens)?)?;
    // Every slot holds the page's prompt (KV, DeltaNet state, conv window).
    for s in 0..nslots {
        m.vision.embed_to(&m.gpu, &m.weights, &vb, &ids, prompt::PREFIX.len(), &pb.h)?;
        m.text.prefill(&m.gpu, &m.weights, &pb, &slots, &[s], None)?;
    }
    let db = m.text.decode_buf(&m.gpu, nslots, slots.cap())?;
    println!("spec-a0: device {} | context {l} | slots {nslots} x {} positions | {} reps", m.gpu.device_name(), slots.cap(), a.reps);
    std::thread::sleep(std::time::Duration::from_secs(a.settle));
    let cfgs = a0_configs(l, pos);
    let step = |c: &A0Cfg| {
        let s = ProfileStep { rows: &c.rows, gdn: c.gdn.as_deref(), extra: c.extra };
        m.text.profile_step(&m.gpu, &m.weights, &slots, &db, &s)
    };
    for c in &cfgs {
        step(c)?; // warm-up
    }
    let mut samples: Vec<Vec<(f64, f64)>> = vec![Vec::new(); cfgs.len()];
    let mut tsv = format!("# spec-a0 context {l} cap {} device {}\nkind\tpages\trows\twidest\textra\trep\tgpu_ms\twall_ms\n", slots.cap(), m.gpu.device_name());
    for rep in 0..a.reps {
        for (c, out) in cfgs.iter().zip(&mut samples) {
            let (g, w) = step(c)?;
            out.push((g, w));
            tsv += &format!("{}\t{}\t{}\t{}\t{}\t{rep}\t{:.4}\t{:.4}\n", c.kind, c.pages, c.rows.len(), c.widest, c.extra, g * 1e3, w * 1e3);
        }
    }
    if let Some(p) = &a.a0_out {
        std::fs::write(p, &tsv).map_err(|e| format!("{p}: {e}"))?;
    }
    println!("{:6} {:>5} {:>4} {:>6} {:>5} {:>9} {:>9} {:>9} {:>9}", "kind", "pages", "rows", "widest", "extra", "gpu med", "gpu min", "wall med", "wall-gpu");
    for (c, s) in cfgs.iter().zip(&samples) {
        let g: Vec<f64> = s.iter().map(|x| x.0 * 1e3).collect();
        let w: Vec<f64> = s.iter().map(|x| x.1 * 1e3).collect();
        let gap: Vec<f64> = s.iter().map(|x| (x.1 - x.0) * 1e3).collect();
        println!(
            "{:6} {:>5} {:>4} {:>6} {:>5} {:>9.3} {:>9.3} {:>9.3} {:>9.3}",
            c.kind,
            c.pages,
            c.rows.len(),
            c.widest,
            c.extra,
            median(&g),
            g.iter().copied().fold(f64::INFINITY, f64::min),
            median(&w),
            median(&gap)
        );
    }
    Ok(())
}

/// `--spec-a1`: what the per-position DeltaNet dispatches of a verify round
/// cost (see the module comment).
fn spec_a1(m: &Model, first: &Rgb8, grid: Grid, a: &Args) -> Result<(), String> {
    use ovis_engine::text::{Slots, Strip};
    let ids = prompt::ids(grid.tokens());
    let l = ids.len();
    let (posid, delta) = prompt::mrope_positions(grid.height / 2, grid.width / 2);
    let pos = i(l) + delta;
    let vb = m.vision.batch(&m.gpu, grid, 1)?;
    let mut pixels = vec![0f32; grid.patches() * PATCH_DIM];
    preprocess::patchify(first, grid, &mut pixels);
    m.vision.encode(&m.gpu, &m.weights, &vb, &pixels, None)?;
    let pb = m.text.prefill_buf(&m.gpu, 1, &posid.concat())?;
    let nslots = 4;
    let slots = Slots::with_banks(&m.gpu, nslots, slot_cap(l, a.max_tokens)?, 4)?;
    let mut tok = 0;
    for s in 0..nslots {
        m.vision.embed_to(&m.gpu, &m.weights, &vb, &ids, prompt::PREFIX.len(), &pb.h)?;
        tok = m.text.prefill(&m.gpu, &m.weights, &pb, &slots, &[s], None).map_err(|e| e.to_string())?.0[0];
    }
    let db = m.text.decode_buf(&m.gpu, 16, slots.cap())?;
    println!("spec-a1: device {} | context {l} | slots {nslots} x {} positions, 4 banks | {} reps", m.gpu.device_name(), slots.cap(), a.reps);
    std::thread::sleep(std::time::Duration::from_secs(a.settle));
    let inputs = [tok; 5];
    let mut cfgs: Vec<(usize, usize)> = Vec::new();
    for p in [1usize, 2, 4] {
        for w in 1..=5 {
            if p * w <= 16 {
                cfgs.push((p, w));
            }
        }
    }
    let round = |p: usize, w: usize, merged: bool| {
        let strips: Vec<Strip> = (0..p).map(|s| Strip { slot: s, len: l, pos, group: s, bank: 0, inputs: &inputs[..w] }).collect();
        let g = if merged {
            m.text.profile_round_merged(&m.gpu, &m.weights, &slots, &db, &strips)
        } else {
            m.text.verify_round(&m.gpu, &m.weights, &slots, &db, &strips).map(|r| r.1)
        };
        g.map(|g| g * 1e3)
    };
    // Per configuration: GPU ms per round, per-position dispatches then one dispatch for all positions.
    let mut samples: Vec<[Vec<f64>; 2]> = vec![[Vec::new(), Vec::new()]; cfgs.len()];
    let mut tsv = format!("# spec-a1 context {l} cap {} device {}\npages\twidth\trows\tmerged\trep\tgpu_ms\n", slots.cap(), m.gpu.device_name());
    for rep in 0..=a.reps {
        for (c, out) in cfgs.iter().zip(&mut samples) {
            for merged in [false, true] {
                let g = round(c.0, c.1, merged)?;
                if rep > 0 {
                    out[usize::from(merged)].push(g);
                    tsv += &format!("{}\t{}\t{}\t{}\t{rep}\t{g:.4}\n", c.0, c.1, c.0 * c.1, u8::from(merged));
                }
            }
        }
    }
    if let Some(p) = &a.a0_out {
        std::fs::write(p, &tsv).map_err(|e| format!("{p}: {e}"))?;
    }
    println!("{:>5} {:>5} {:>4} {:>12} {:>12} {:>10} {:>7}", "pages", "width", "rows", "per-pos med", "merged med", "extra ms", "share");
    for (c, s) in cfgs.iter().zip(&samples) {
        let (e, g) = (median(&s[0]), median(&s[1]));
        println!("{:>5} {:>5} {:>4} {:>12.3} {:>12.3} {:>10.3} {:>6.1}%", c.0, c.1, c.0 * c.1, e, g, e - g, 100.0 * (e - g) / e);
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
