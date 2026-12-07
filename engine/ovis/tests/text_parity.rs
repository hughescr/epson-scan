//! Parity of the text decoder against the mlx-vlm reference dumps.
//!
//! Prefill is fed the reference's own `inputs_embeds` (f32 variant), so the
//! text stack is checked in isolation: hidden states after layers 0
//! (DeltaNet), 3 (first attention layer) and 23, and the logits of the last
//! prompt position. Decode is checked token for token against mlx-vlm's
//! greedy output for batch sizes 1, 2, 3 and 8 (pages repeated to fill).
//!
//! Needs the model in the LM Studio store and the dumps from
//! `ref/ovis_ref.py dump --f32` (ARCHITECTURE.md, "Reproduce").

use ovis_engine::Model;
use ovis_engine::refdump::{self, RefCase, diff};
use ovis_engine::sys;
use ovis_engine::text::{PrefillCapture, RowInit, Slots};

const CASES_SMALL: [&str; 2] = ["upright_png", "rotated_png"];
const CASES_PAGES: [&str; 3] = ["page_letter_jpg", "page_dense_jpg", "page_codes_jpg"];
const MAX_TOKENS: usize = 4096;

fn case(variant: &str, name: &str) -> RefCase {
    RefCase::open(&refdump::ref_root().join(variant).join(name))
        .unwrap_or_else(|e| panic!("reference dump missing ({e}); run engine/ovis/ref/ovis_ref.py dump --f32 (ARCHITECTURE.md, Reproduce)"))
}

/// Prefills `names` (all the same prompt length) as one batch from the f32
/// reference embeddings into slots `slot0..`; checks hidden states and logits.
/// Returns the decode rows.
fn prefill_and_check(m: &Model, slots: &Slots, names: &[&str], slot0: usize, tol: f32) -> Vec<RowInit> {
    let rcs: Vec<RefCase> = names.iter().map(|n| case("f32", n)).collect();
    let posid = rcs[0].i32("position_ids").unwrap();
    let l = posid.len() / 3;
    let pb = m.text.prefill_buf(&m.gpu, rcs.len(), &posid);
    for (p, rc) in rcs.iter().enumerate() {
        assert!(rc.i32("position_ids").unwrap() == posid, "batch must share one prompt layout");
        sys::write(&pb.h, p * l * 1024, &rc.f32("inputs_embeds").unwrap());
    }
    let mut cap = PrefillCapture { want: vec![0, 3, 23], ..PrefillCapture::default() };
    let slot_ids: Vec<usize> = (slot0..slot0 + rcs.len()).collect();
    let (first, secs) = m.text.prefill(&m.gpu, &m.weights, &pb, slots, &slot_ids, Some(&mut cap)).unwrap();
    println!("prefill of {} x {l} rows: {secs:.3} s GPU (split for capture)", rcs.len());
    let vocab = m.text.vocab();
    let mut rows = Vec::new();
    for (p, (rc, name)) in rcs.iter().zip(names).enumerate() {
        for (layer, h) in &cap.layers {
            let got = &h[p * l * 1024..(p + 1) * l * 1024];
            let d = diff(got, &rc.f32(&format!("layer{layer}_out")).unwrap());
            println!(
                "{name:16} layer{layer:<2} max_abs {:.3e} max_abs/ref_max {:.3e} rms {:.3e} (ref_max {:.3e})",
                d.max_abs, d.max_rel_to_scale, d.rms, d.ref_max
            );
            assert!(d.max_rel_to_scale <= tol, "{name} layer {layer}: {d:?}");
        }
        let lg = &cap.logits[p * vocab..(p + 1) * vocab];
        let want = rc.f32("first_logits").unwrap();
        let d = diff(lg, &want);
        let bf = diff(&case("bf16", name).f32("first_logits").unwrap(), &want);
        println!(
            "{name:16} logits   max_abs {:.3e} max_abs/ref_max {:.3e} rms {:.3e} (mlx bf16 vs f32: {:.3e}, rms {:.3e})",
            d.max_abs, d.max_rel_to_scale, d.rms, bf.max_rel_to_scale, bf.rms
        );
        assert!(d.max_rel_to_scale <= tol, "{name} logits: {d:?}");
        let toks = rc.i32("tokens").unwrap();
        assert_eq!(first[p], toks[0], "{name}: first token");
        let next_pos = posid[2 * l + l - 1] + 1;
        rows.push(RowInit { slot: slot0 + p, first: first[p], len: l, pos: next_pos, max_tokens: MAX_TOKENS });
    }
    rows
}

fn check_tokens(names: &[&str], got: &[Vec<i32>], label: &str) {
    for (name, toks) in names.iter().zip(got) {
        let want = case("bf16", name).i32("tokens").unwrap();
        let first_diff = toks.iter().zip(&want).position(|(a, b)| a != b);
        println!("{label} {name:16} tokens {} (ref {}) first diff {:?}", toks.len(), want.len(), first_diff);
        assert_eq!(toks, &want, "{label} {name}: tokens differ from mlx-vlm greedy output");
    }
}

#[test]
fn text_small_prefill_and_decode() {
    let m = Model::load(&ovis_engine::default_model_dir()).unwrap();
    let slots = Slots::new(&m.gpu, 2, 607 + MAX_TOKENS + 1);
    // The two images have different grids: prefill separately, decode together
    // (rows of different lengths in one batch).
    let mut rows = prefill_and_check(&m, &slots, &CASES_SMALL[..1], 0, 2e-3);
    rows.extend(prefill_and_check(&m, &slots, &CASES_SMALL[1..], 1, 2e-3));
    let db = m.text.decode_buf(&m.gpu, 2, slots.cap);
    let (out, st) = m.text.decode(&m.gpu, &m.weights, &slots, &db, &rows).unwrap();
    println!("decode {st:?}");
    check_tokens(&CASES_SMALL, &out, "batch 2");
}

/// Full pages: prefill parity, then decode for batch sizes 1, 2, 3 and 8.
/// The prefill state is written once per page into its own slot; the
/// batch-of-8 run repeats pages in extra slots prefilled separately.
#[test]
fn text_pages_prefill_and_decode_batches() {
    let m = Model::load(&ovis_engine::default_model_dir()).unwrap();
    let l = case("f32", CASES_PAGES[0]).i32("input_ids").unwrap().len();
    let slots = Slots::new(&m.gpu, 8, l + MAX_TOKENS + 1);
    // Prefill parity with all three pages in one batch.
    let rows = prefill_and_check(&m, &slots, &CASES_PAGES, 0, 3e-2);
    let rcs: Vec<RefCase> = CASES_PAGES.iter().map(|n| case("f32", n)).collect();
    let posid = rcs[0].i32("position_ids").unwrap();
    let pb = m.text.prefill_buf(&m.gpu, 1, &posid);
    let page_of_slot = [0usize, 1, 2, 0, 1, 2, 0, 1];
    let db = m.text.decode_buf(&m.gpu, 8, slots.cap);
    for batch in [1usize, 2, 3, 8] {
        let mut runs: Vec<RowInit> = Vec::new();
        let mut names = Vec::new();
        for (slot, &p) in page_of_slot.iter().enumerate().take(batch) {
            runs.push(RowInit { slot, ..rows[p] });
            names.push(CASES_PAGES[p]);
        }
        // Decode mutates slot state, so re-prefill the slots used by this batch first.
        for (slot, &p) in page_of_slot.iter().enumerate().take(batch) {
            sys::write(&pb.h, 0, &rcs[p].f32("inputs_embeds").unwrap());
            m.text.prefill(&m.gpu, &m.weights, &pb, &slots, &[slot], None).unwrap();
        }
        let (out, st) = m.text.decode(&m.gpu, &m.weights, &slots, &db, &runs).unwrap();
        println!("batch {batch}: {st:?}");
        check_tokens(&names, &out, &format!("batch {batch}"));
    }
}
