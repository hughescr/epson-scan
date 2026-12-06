//! Parity against the mlx-vlm reference dumps (ref/dump_reference.py).
//!
//! Needs the model (LM Studio store, or PADDLE_MODEL_DIR), the dumps
//! (PADDLE_REF_DIR, default the scratch path below) and a Metal GPU. When the
//! dumps or model are missing the tests print SKIP and pass.

use paddle_engine::num::{compare, rel_rms_cos};
use paddle_engine::preprocess::{load_png, preprocess};
use paddle_engine::reference::RefSet;
use paddle_engine::vision::{D, OUT, Taps};
use paddle_engine::{Engine, default_model_dir};
use std::path::PathBuf;

fn ref_dir() -> PathBuf {
    std::env::var_os("PADDLE_REF_DIR").map(PathBuf::from).unwrap_or_else(|| std::env::temp_dir().join("engine-paddle/refdump"))
}

fn setup() -> Option<(RefSet, PathBuf)> {
    let rd = ref_dir();
    let md = default_model_dir();
    if !rd.join("index.json").exists() || !md.join("model.safetensors").exists() {
        eprintln!("SKIP: reference dumps ({}) or model ({}) missing", rd.display(), md.display());
        return None;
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
        let p = preprocess(&img, &cfg.pre);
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
        assert_eq!(mismatches, 0, "{}: preprocessing not bit-exact", r.name);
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
    let crops: Vec<_> = refs.inputs.iter().map(|r| preprocess(&load_png(&r.image).unwrap(), &eng.cfg.pre)).collect();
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
        // tower by rel-RMS 0.011-0.077 at vision_out and 0.015-0.092 at the
        // projector, worst-row cosine down to 0.72: bf16 rounding noise, not a
        // bug, sets the floor (near-constant background patches amplify it
        // through LayerNorm). The decoder's greedy tokens are the final check.
        for (stem, got, width, max_rms, min_mean_cos) in [
            ("vis_embed", &taps.embed[row * D..(row + n) * D], D, 0.001f32, 0.99999f32),
            ("vis_layer0", &taps.layer0[row * D..(row + n) * D], D, 0.01, 0.9999),
            ("vision_out", &taps.vision_out[row * D..(row + n) * D], D, 0.1, 0.99),
            ("projector_out", &proj[..], OUT, 0.1, 0.99),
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

/// Full pipeline, all reference crops in ONE batch (packed prefill, batched
/// decode with per-row early stop). Gate: greedy tokens identical to mlx-vlm
/// for every crop. First-step logits are reported (bf16; not gated: the
/// vision noise floor above propagates into them).
#[test]
fn ocr_batch_tokens_exact() {
    let Some((refs, md)) = setup() else { return };
    let eng = Engine::load(&md).unwrap();
    let tok = paddle_engine::tokenizer::Tokenizer::load(&md).unwrap();
    let crops: Vec<_> = refs.inputs.iter().map(|r| preprocess(&load_png(&r.image).unwrap(), &eng.cfg.pre)).collect();
    let (_, g) = eng.ocr(&crops, 512, true).unwrap();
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
