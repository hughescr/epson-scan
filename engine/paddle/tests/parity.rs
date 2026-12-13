//! Parity against the mlx-vlm reference dumps (ref/dump_reference.py).
//!
//! Needs the model (scand's model folder, or PADDLE_MODEL_DIR), the dumps
//! (PADDLE_REF_DIR, default the scratch path below) and a Metal GPU. When the
//! dumps or model are missing the tests fail, unless ENGINE_SKIP_GPU_TESTS=1:
//! then they print SKIPPED and pass.

use paddle_engine::num::{compare, rel_rms_cos};
use paddle_engine::preprocess::{Rgb, decode_image, preprocess};

/// Decode a reference image (PNG or JPEG) with the engine's decoders.
fn load_png(p: &std::path::Path) -> Result<Rgb, String> {
    decode_image(&std::fs::read(p).map_err(|e| e.to_string())?)
}
use paddle_engine::reference::RefSet;
use paddle_engine::vision::{D, OUT, Taps};
use paddle_engine::{Engine, default_model_dir};
use std::path::PathBuf;

fn ref_dir() -> PathBuf {
    std::env::var_os("PADDLE_REF_DIR").map(PathBuf::from).unwrap_or_else(|| std::env::temp_dir().join("engine-paddle/refdump"))
}

/// The reference dumps and the model, or a failure saying which is missing.
/// With `ENGINE_SKIP_GPU_TESTS=1` a missing input prints `SKIPPED:` and the
/// test returns instead.
fn setup() -> Option<(RefSet, PathBuf)> {
    let rd = ref_dir();
    let md = default_model_dir();
    let mut missing = Vec::new();
    if !rd.join("index.json").exists() {
        missing.push(format!("reference dumps at {} (set PADDLE_REF_DIR; ARCHITECTURE.md section 10)", rd.display()));
    }
    if !md.join("model.safetensors").exists() {
        missing.push(format!("model at {} (set PADDLE_MODEL_DIR)", md.display()));
    }
    if !missing.is_empty() {
        let what = missing.join(" and ");
        if std::env::var_os("ENGINE_SKIP_GPU_TESTS").is_some_and(|v| v == "1") {
            eprintln!("SKIPPED: {what} missing (ENGINE_SKIP_GPU_TESTS=1)");
            return None;
        }
        panic!("{what} missing; set ENGINE_SKIP_GPU_TESTS=1 to skip the GPU tests");
    }
    Some((RefSet::load(&rd).expect("load refs"), md))
}

/// Preprocessing must be bit-exact (Pillow bicubic + normalisation + bf16).
#[test]
fn preprocess_bit_exact() {
    let Some((refs, md)) = setup() else { return };
    let cfg = paddle_engine::config::Config::load(&md).unwrap();
    for r in &refs.inputs {
        let img = load_png(&r.image).unwrap();
        let p = preprocess(&img, &cfg.pre).unwrap();
        assert_eq!((p.grid.gh, p.grid.gw), r.grid, "{}: grid", r.name);
        let (want, shape) = r.tensor("pixel_values").unwrap();
        assert_eq!(shape, vec![p.grid.patches(), 3, 14, 14]);
        let mut mismatches = 0usize;
        for n in 0..p.grid.patches() {
            for c in 0..3 {
                for y in 0..14 {
                    for x in 0..14 {
                        let w = want[((n * 3 + c) * 14 + y) * 14 + x];
                        let g = paddle_engine::num::bf16_to_f32(p.data[((n * 14 + y) * 14 + x) * 3 + c]);
                        mismatches += usize::from(g != w);
                    }
                }
            }
        }
        eprintln!("{}: grid {:?}, pixel mismatches {mismatches}/{}", r.name, r.grid, want.len());
        let jpeg = r.image.extension().is_some_and(|e| e.eq_ignore_ascii_case("jpg") || e.eq_ignore_ascii_case("jpeg"));
        if jpeg {
            // zune-jpeg vs Pillow's libjpeg-turbo: samples differ by at most 1
            // (measured 0.2-0.25% of samples on the fixture JPEGs).
            assert!(mismatches * 100 < want.len(), "{}: JPEG decode differs in over 1% of values", r.name);
        } else {
            assert_eq!(mismatches, 0, "{}: preprocessing not bit-exact", r.name);
        }
    }
}

/// The fixed prompt ids equal the reference tokenisation.
#[test]
fn prompt_ids_match() {
    use paddle_engine::tokenizer::prompt::{PREFIX, SUFFIX};
    let Some((refs, _)) = setup() else { return };
    for r in &refs.inputs {
        let n_img = r.grid.0 * r.grid.1 / 4;
        let mut ids = PREFIX.to_vec();
        ids.extend(std::iter::repeat_n(100295u32, n_img));
        ids.extend_from_slice(&SUFFIX);
        assert_eq!(ids, r.input_ids, "{}", r.name);
    }
}

#[test]
fn detokenize_matches() {
    let Some((refs, md)) = setup() else { return };
    let tok = paddle_engine::tokenizer::Tokenizer::load(&md).unwrap();
    for r in &refs.inputs {
        assert_eq!(tok.decode(&r.tokens), r.text, "{}", r.name);
    }
}

/// Vision encoder + projector, all reference crops in ONE batch.
#[test]
fn vision_batch_parity() {
    let Some((refs, md)) = setup() else { return };
    assert!(refs.torch_interp, "dumps must use --torch-interp (engine implements PyTorch interpolation)");
    let eng = Engine::load(&md).unwrap();
    let crops: Vec<_> = refs.inputs.iter().map(|r| preprocess(&load_png(&r.image).unwrap(), &eng.cfg.pre).unwrap()).collect();
    let mut taps = Taps::default();
    let out = eng.encode_images(&crops, Some(&mut taps)).unwrap();
    let mut row = 0usize;
    for (i, r) in refs.inputs.iter().enumerate() {
        let n = crops[i].grid.patches();
        let tok0 = out.token_offsets[i];
        let ntok = n / 4;
        let proj: Vec<f32> = paddle_engine::vision::to_f32(&out.tokens[tok0 * OUT..(tok0 + ntok) * OUT]);
        // Gates: relative RMS error and mean per-row cosine. Max abs/rel and
        // the worst row are reported, not gated. Scale of the gates: on these
        // inputs mlx-vlm's own bf16 run differs from its f32 run of the same
        // tower by rel-RMS 0.011-0.077 at vision_out and 0.015-0.100 at the
        // projector, worst-row cosine down to 0.40: bf16 rounding noise, not a
        // bug, sets the floor (near-constant background patches amplify it
        // through LayerNorm). Two independent bf16 runs differ by up to about
        // sqrt(2) times that (measured: 0.142 at the projector on the
        // synthetic letter's block09, whose MLX bf16-vs-f32 figure is 0.100).
        // The decoder's greedy tokens are the final check.
        for (stem, got, width, max_rms, min_mean_cos) in [
            ("vis_embed", &taps.embed[row * D..(row + n) * D], D, 0.001f32, 0.99999f32),
            ("vis_layer0", &taps.layer0[row * D..(row + n) * D], D, 0.01, 0.9999),
            ("vision_out", &taps.vision_out[row * D..(row + n) * D], D, 0.11, 0.99),
            ("projector_out", &proj[..], OUT, 0.15, 0.98),
        ] {
            let (want, _) = r.tensor(stem).unwrap();
            let (abs, rel) = compare(got, &want);
            let (rms, min_cos, mean_cos) = rel_rms_cos(got, &want, width);
            eprintln!(
                "{:12} {:14} rel_rms {rms:.5} mean_cos {mean_cos:.6} min_cos {min_cos:.5} max_abs {abs:.4} max_rel {rel:.5}",
                r.name, stem
            );
            assert!(rms <= max_rms && mean_cos >= min_mean_cos, "{} {stem}: rel_rms {rms} mean_cos {mean_cos}", r.name);
        }
        row += n;
    }
    eprintln!("vision GPU time {:.4} s for {row} patches", out.gpu_seconds);
}

/// Decode variants and batch compositions must not change any token:
/// serial vs concurrent encoder, fused vs unfused lm_head + argmax, a tiny KV
/// reservation that forces every sequence to regrow its cache, each crop
/// alone, and the batch in reverse order.
#[test]
fn ocr_variants_and_batches_identical() {
    use paddle_engine::text::DecodeOpts;
    let Some((refs, md)) = setup() else { return };
    let eng = Engine::load(&md).unwrap();
    let crops: Vec<_> = refs.inputs.iter().map(|r| preprocess(&load_png(&r.image).unwrap(), &eng.cfg.pre).unwrap()).collect();
    let want: Vec<&Vec<u32>> = refs.inputs.iter().map(|r| &r.tokens).collect();
    let def = DecodeOpts::default();
    for (label, reserve, opts) in [
        ("serial unfused", 512, DecodeOpts { concurrent: false, fused_head: false, ..def }),
        ("concurrent unfused", 512, DecodeOpts { fused_head: false, ..def }),
        ("serial fused", 512, DecodeOpts { concurrent: false, ..def }),
        ("reserve 3 (regrow)", 3, def),
    ] {
        let (_, g) = eng.ocr(&crops, reserve, &opts, false).unwrap();
        let got: Vec<&Vec<u32>> = g.tokens.iter().collect();
        eprintln!("{label:20} regrows {} decode GPU {:.4} s over {} steps", g.regrows, g.decode_gpu_s, g.decode_steps);
        assert_eq!(got, want, "{label}");
        assert!(g.truncated.iter().all(|t| !t), "{label}: nothing reaches the cap");
        if reserve < 10 {
            assert!(g.regrows > 0, "{label}: expected cache regrowth");
        }
    }
    for (i, c) in crops.iter().enumerate() {
        let (_, g) = eng.ocr(std::slice::from_ref(c), 64, &def, false).unwrap();
        assert_eq!(&g.tokens[0], want[i], "{} alone", refs.inputs[i].name);
    }
    let rev: Vec<_> = crops.iter().rev().cloned().collect();
    let (_, g) = eng.ocr(&rev, 128, &def, false).unwrap();
    for (i, t) in g.tokens.iter().rev().enumerate() {
        assert_eq!(t, want[i], "{} in reversed batch", refs.inputs[i].name);
    }
    // A cap below the reference length marks the crop truncated.
    let (_, g) = eng.ocr(&crops, 8, &DecodeOpts { cap: 8, ..def }, false).unwrap();
    for (i, r) in refs.inputs.iter().enumerate() {
        assert_eq!(g.truncated[i], r.tokens.len() > 8, "{} truncation flag", r.name);
        assert_eq!(&g.tokens[i][..], &r.tokens[..r.tokens.len().min(8)], "{} truncated prefix", r.name);
    }
}

/// Public API: encoded PNGs and raw RGB8 give the reference text, a bad crop
/// fails alone, and splitting the job into several overlapped batches (tiny
/// batches, hints that force regrowth) changes nothing.
#[test]
fn api_read_crops() {
    use paddle_engine::api::{Crop, CropImage, ReadError, ReadOptions};
    let Some((refs, md)) = setup() else { return };
    let eng = Engine::load(&md).unwrap();
    let mut crops: Vec<Crop> = refs
        .inputs
        .iter()
        .map(|r| Crop { image: CropImage::Encoded(std::fs::read(&r.image).unwrap()), max_tokens: Some(r.tokens.len()) })
        .collect();
    let first = load_png(&refs.inputs[0].image).unwrap();
    crops.push(Crop { image: CropImage::Encoded(b"not an image".to_vec()), max_tokens: None });
    crops.push(Crop { image: CropImage::Rgb8 { width: first.width, height: first.height, data: first.data }, max_tokens: None });
    crops.push(Crop { image: CropImage::Rgb8 { width: 10, height: 10, data: vec![0; 7] }, max_tokens: None });
    let n = refs.inputs.len();
    for (label, opts) in [
        ("default", ReadOptions::default()),
        ("batches of 3, no overlap", ReadOptions { max_batch_crops: 3, overlap: false, ..Default::default() }),
        ("batches of 2, overlap", ReadOptions { max_batch_crops: 2, ..Default::default() }),
    ] {
        let (out, st) = eng.read_crops_with_stats(&crops, &opts);
        eprintln!("{label}: {} batches, wall {:.3} s", st.batches, st.wall);
        for (i, r) in refs.inputs.iter().enumerate() {
            assert_eq!(out[i].as_ref().ok(), Some(&r.text), "{label}: {}", r.name);
        }
        assert!(matches!(out[n], Err(ReadError::Image(_))), "{label}: bad bytes");
        assert_eq!(out[n + 1].as_ref().ok(), Some(&refs.inputs[0].text), "{label}: RGB8");
        assert!(matches!(out[n + 2], Err(ReadError::Image(_))), "{label}: short RGB8 buffer");
    }
    // Hints far below the real length: the cache regrows, the text is unchanged.
    let small: Vec<Crop> = crops[..n].iter().map(|c| Crop { max_tokens: Some(1), ..c.clone() }).collect();
    let (out, st) = eng.read_crops_with_stats(&small, &ReadOptions::default());
    assert!(st.regrows > 0);
    for (i, r) in refs.inputs.iter().enumerate() {
        assert_eq!(out[i].as_ref().ok(), Some(&r.text), "hint 1: {}", r.name);
    }
}

/// `--scale` on small crops (145x49 and 435x53 used to panic with `capacity
/// overflow`) reads like the unscaled crop; a crop outside the source limits
/// and absurd bounds fail alone, as image errors.
#[test]
fn api_small_crops_and_unusable_sizes() {
    use paddle_engine::api::{Crop, CropImage, ReadError, ReadOptions};
    let Some((refs, md)) = setup() else { return };
    let eng = Engine::load(&md).unwrap();
    let rgb = |width: usize, height: usize| Crop {
        image: CropImage::Rgb8 { width, height, data: vec![200; width * height * 3] },
        max_tokens: Some(8),
    };
    let good = Crop {
        image: CropImage::Encoded(std::fs::read(&refs.inputs[0].image).unwrap()),
        max_tokens: Some(refs.inputs[0].tokens.len()),
    };
    let crops = [rgb(145, 49), rgb(435, 53), good, rgb(1, 70_000)];
    for scale in [None, Some(0.5), Some(0.25)] {
        let opts = ReadOptions { pixel_scale: scale, ..Default::default() };
        let (out, st) = eng.read_crops_with_stats(&crops, &opts);
        for (i, r) in out[..2].iter().enumerate() {
            assert!(matches!(r, Ok(_) | Err(ReadError::Truncated { .. })), "{scale:?}: small crop {i}: {r:?}");
        }
        if scale.is_none() {
            assert_eq!(out[2].as_ref().ok(), Some(&refs.inputs[0].text));
        } else {
            assert!(out[2].is_ok(), "{scale:?}: good crop: {:?}", out[2]);
        }
        // A 1 x 70,000 strip is over the 40,000 px side limit (and 200:1) at any scale.
        assert!(matches!(out[3], Err(ReadError::Image(_))), "1x70000 crop: {:?}", out[3]);
        // Small crops are planned at their unscaled sizes: 14x42 and 10x70 patch grids.
        assert!(st.patches >= 14 * 42 + 10 * 70, "{scale:?}: {} patches", st.patches);
    }
    let absurd = ReadOptions { min_pixels: Some(usize::MAX), ..Default::default() };
    for r in eng.read_crops(&crops, &absurd) {
        assert!(matches!(r, Err(ReadError::Image(_))), "absurd min_pixels: {r:?}");
    }
}

/// Full pipeline, all reference crops in ONE batch (packed prefill, batched
/// decode with per-row early stop). Gate: greedy tokens identical to mlx-vlm
/// for every crop. First-step logits are reported (bf16; not gated: the
/// vision noise floor above propagates into them).
#[test]
fn ocr_batch_tokens_exact() {
    let Some((refs, md)) = setup() else { return };
    let eng = Engine::load(&md).unwrap();
    let tok = paddle_engine::tokenizer::Tokenizer::load(&md).unwrap();
    let crops: Vec<_> = refs.inputs.iter().map(|r| preprocess(&load_png(&r.image).unwrap(), &eng.cfg.pre).unwrap()).collect();
    let (_, g) = eng.ocr(&crops, 512, &paddle_engine::text::DecodeOpts::default(), true).unwrap();
    let logits = g.first_logits.as_ref().unwrap();
    let v = eng.cfg.text.vocab;
    let mut failures = Vec::new();
    for (i, r) in refs.inputs.iter().enumerate() {
        let got_l = paddle_engine::vision::to_f32(&logits[i * v..(i + 1) * v]);
        let (want_l, _) = r.tensor("logits0").unwrap();
        let (abs, _) = compare(&got_l, &want_l);
        let (rms, _, _) = rel_rms_cos(&got_l, &want_l, v);
        let same = g.tokens[i] == r.tokens;
        let first_diff = g.tokens[i].iter().zip(&r.tokens).position(|(a, b)| a != b);
        eprintln!(
            "{:12} tokens {:3}/{:3} exact {same} first_diff {first_diff:?}  logits0 rel_rms {rms:.5} max_abs {abs:.4}",
            r.name,
            g.tokens[i].len(),
            r.tokens.len()
        );
        if !same {
            failures.push(format!("{}: got {:?} want {:?}", r.name, tok.decode(&g.tokens[i]), r.text));
        }
    }
    eprintln!("prefill GPU {:.4} s, decode GPU {:.4} s over {} steps", g.prefill_gpu_s, g.decode_gpu_s, g.decode_steps);
    assert!(failures.is_empty(), "token mismatches:\n{}", failures.join("\n"));
}
