//! OCR of image files through the public API (`Engine::read_crops`).
//!
//! Usage: paddle-read [OPTIONS] FILE[@HINT]...
//!   FILE      PNG or JPEG crop; @HINT: upper estimate of its output tokens
//!   --hint N            hint for files without @HINT
//!   --budget-gb X       memory budget (default 8)
//!   --max-batch N       crops per batch (default 64)
//!   --no-overlap        do not overlap the next batch's vision with decode
//!   --serial            serial decode encoder;  --unfused: separate lm_head + argmax
//!   --min-pixels N / --max-pixels N   override the model's resize bounds
//!   --scale X           cap each crop at X^2 of its pixels (X = 2/3: 200 dpi equivalent)
//!   --repeat N          the file list N times in one job (benchmarking)
//!   --reps N            run the job N times; timings are the minimum (after 1 warm-up when N > 1)
//!   --quiet             no text output
//!   --truth             score against FILE's ground truth: the .txt with the
//!                       same stem up to the first '.', so piece files
//!                       `b07.p0.png`, `b07.p1.png` are joined (newline) and
//!                       scored against `b07.txt`. Prints word and character
//!                       edit distances (whitespace-normalised).
//! Text goes to stdout (`== FILE` then the text); timings to stderr.

use paddle_engine::api::{Crop, CropImage, ReadError, ReadOptions, ReadStats};
use paddle_engine::{Engine, default_model_dir};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::time::Instant;

fn levenshtein<T: PartialEq>(a: &[T], b: &[T]) -> usize {
    let mut prev: Vec<usize> = (0..=b.len()).collect();
    let mut cur = vec![0; b.len() + 1];
    for (i, x) in a.iter().enumerate() {
        cur[0] = i + 1;
        for (j, y) in b.iter().enumerate() {
            cur[j + 1] = (prev[j] + usize::from(x != y)).min(prev[j + 1] + 1).min(cur[j] + 1);
        }
        std::mem::swap(&mut prev, &mut cur);
    }
    prev[b.len()]
}

fn normalise(s: &str) -> String {
    s.split_whitespace().collect::<Vec<_>>().join(" ")
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut opts = ReadOptions::default();
    let (mut hint, mut repeat, mut reps, mut quiet, mut truth) = (None, 1usize, 1usize, false, false);
    let mut files: Vec<(PathBuf, Option<usize>)> = Vec::new();
    let mut it = args.iter();
    while let Some(a) = it.next() {
        let mut num = |name: &str| -> Result<f64, String> {
            it.next().and_then(|v| v.parse().ok()).ok_or_else(|| format!("{name} needs a number"))
        };
        match a.as_str() {
            "--hint" => hint = Some(num("--hint")? as usize),
            "--budget-gb" => opts.memory_budget = (num("--budget-gb")? * f64::from(1u32 << 30)) as usize,
            "--max-batch" => opts.max_batch_crops = num("--max-batch")? as usize,
            "--no-overlap" => opts.overlap = false,
            "--serial" => opts.decode.concurrent = false,
            "--unfused" => opts.decode.fused_head = false,
            "--min-pixels" => opts.min_pixels = Some(num("--min-pixels")? as usize),
            "--max-pixels" => opts.max_pixels = Some(num("--max-pixels")? as usize),
            "--scale" => opts.pixel_scale = Some(num("--scale")?),
            "--repeat" => repeat = num("--repeat")? as usize,
            "--reps" => reps = num("--reps")? as usize,
            "--quiet" => quiet = true,
            "--truth" => truth = true,
            f if f.starts_with("--") => return Err(format!("unknown option {f}").into()),
            f => {
                let (path, h) = match f.rsplit_once('@') {
                    Some((p, n)) if n.parse::<usize>().is_ok() => (p, n.parse().ok()),
                    _ => (f, None),
                };
                files.push((PathBuf::from(path), h));
            }
        }
    }
    if files.is_empty() {
        eprintln!("usage: paddle-read [--hint N] [--budget-gb X] [--max-batch N] [--no-overlap] [--truth] FILE[@HINT]...");
        std::process::exit(2);
    }
    let t = Instant::now();
    let eng = Engine::load(&default_model_dir())?;
    eprintln!("engine load {:.3} s", t.elapsed().as_secs_f64());
    let mut crops = Vec::new();
    for _ in 0..repeat {
        for (p, h) in &files {
            let bytes = std::fs::read(p).map_err(|e| format!("{}: {e}", p.display()))?;
            crops.push(Crop { image: CropImage::Encoded(bytes), max_tokens: h.or(hint) });
        }
    }
    let mut best: Option<ReadStats> = None;
    let mut results = Vec::new();
    let runs = if reps > 1 { reps + 1 } else { 1 };
    for r in 0..runs {
        let (res, st) = eng.read_crops_with_stats(&crops, &opts);
        if r == 0 && runs > 1 {
            results = res;
            continue;
        }
        if best.as_ref().is_none_or(|b| st.wall < b.wall) {
            best = Some(st);
        }
        results = res;
    }
    let s = best.expect("at least one run");
    if !quiet {
        for ((p, _), r) in files.iter().zip(&results) {
            println!("== {}", p.display());
            match r {
                Ok(t) => println!("{t}"),
                Err(ReadError::Truncated { text }) => println!("{text}\n[truncated at 512 tokens]"),
                Err(e) => println!("[error: {e}]"),
            }
        }
    }
    if truth {
        score(&files, &results);
    }
    eprintln!(
        "{} crops in {} batches, {} patches, {} new tokens, {} decode steps, {} KV regrows",
        s.crops, s.batches, s.patches, s.new_tokens, s.decode_steps, s.regrows
    );
    eprintln!(
        "wall {:.3} s{} | preprocess (CPU threads) {:.3} | vision GPU {:.3} | vision wait {:.3} | prefill GPU {:.3} | decode GPU {:.3}",
        s.wall,
        if reps > 1 { format!(" (min of {reps})") } else { String::new() },
        s.preprocess,
        s.vision_gpu,
        s.vision_wait,
        s.prefill_gpu,
        s.decode_gpu
    );
    Ok(())
}

/// Word and character edit distances against ground-truth .txt files.
fn score(files: &[(PathBuf, Option<usize>)], results: &[Result<String, ReadError>]) {
    let mut groups: BTreeMap<PathBuf, Vec<String>> = BTreeMap::new();
    for ((p, _), r) in files.iter().zip(results) {
        let name = p.file_name().and_then(|n| n.to_str()).unwrap_or_default();
        let stem = name.split('.').next().unwrap_or(name);
        let key = p.parent().unwrap_or(Path::new(".")).join(format!("{stem}.txt"));
        let text = match r {
            Ok(t) | Err(ReadError::Truncated { text: t }) => t.clone(),
            Err(_) => String::new(),
        };
        groups.entry(key).or_default().push(text);
    }
    let (mut we, mut wn, mut ce, mut cn) = (0, 0, 0, 0);
    for (truth_path, pieces) in &groups {
        let Ok(want) = std::fs::read_to_string(truth_path) else {
            println!("SCORE {} missing ground truth", truth_path.display());
            continue;
        };
        let (want, got) = (normalise(&want), normalise(&pieces.join("\n")));
        let (ww, gw): (Vec<&str>, Vec<&str>) = (want.split(' ').collect(), got.split(' ').collect());
        let (wc, gc): (Vec<char>, Vec<char>) = (want.chars().collect(), got.chars().collect());
        let (dw, dc) = (levenshtein(&ww, &gw), levenshtein(&wc, &gc));
        we += dw;
        wn += ww.len();
        ce += dc;
        cn += wc.len();
        let name = truth_path.file_stem().and_then(|n| n.to_str()).unwrap_or_default();
        println!("SCORE {name} words {dw}/{} chars {dc}/{} | {got}", ww.len(), wc.len());
    }
    println!(
        "SCORE TOTAL word errors {we}/{wn} ({:.2}%) char errors {ce}/{cn} ({:.2}%)",
        100.0 * we as f64 / wn.max(1) as f64,
        100.0 * ce as f64 / cn.max(1) as f64
    );
}
