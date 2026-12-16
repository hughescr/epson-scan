//! Parity of the text decoder against the mlx-vlm reference dumps.
//!
//! Prefill is fed the reference's own `inputs_embeds` (f32 variant), so the
//! text stack is checked in isolation: hidden states after layers 0
//! (DeltaNet), 3 (first attention layer) and 23, and the logits of the last
//! prompt position. Decode is checked token for token against mlx-vlm's
//! greedy output for batch sizes 1, 2, 3 and 8 (pages repeated to fill).
//! End to end, a job of pages with different patch grids, decoded together,
//! gives each page exactly the tokens it gets when read alone.
//!
//! Needs the model (`ovis_engine::default_model_dir`) and the dumps from
//! `ref/ovis_ref.py dump --f32` (ARCHITECTURE.md, "Reproduce"); without
//! the dumps the parity tests print `SKIPPED:` with those instructions
//! (`OVIS_REQUIRE_REF=1` makes that a failure). The attention-kernel and
//! mixed-grid tests need only the model and `ref/fixtures`.

use std::path::Path;

use ovis_engine::pipeline::kv_bytes;
use ovis_engine::preprocess::{self, Grid};
use ovis_engine::refdump::{self, RefCase, diff};
use ovis_engine::sys;
use ovis_engine::text::{PrefillCapture, RowInit, Slots};
use ovis_engine::{Engine, Error, Model, ReadOptions};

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
    let pb = m.text.prefill_buf(&m.gpu, rcs.len(), &posid).unwrap();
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
        // The runaway guard is on, as in the engine's defaults: it must not cut a reference page.
        rows.push(RowInit { slot: slot0 + p, first: first[p], len: l, pos: next_pos, max_tokens: MAX_TOKENS, repeat_span: ovis_engine::repeat::SPAN });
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

/// The decode attention kernels (plain, pipelined in groups of 2 and 4
/// keys) give the same bits at the live dispatch width as the plain kernel
/// over the slot capacity, and `Auto` picks the rule's kernel at each edge
/// of the rule, so choosing one by speed cannot change a token
/// (`Text::attn_kernels_bitwise_check` lists the steps).
#[test]
fn decode_attention_kernels_agree_bitwise() {
    let m = Model::load(&ovis_engine::default_model_dir()).unwrap();
    let r = m.text.attn_kernels_bitwise_check(&m.gpu);
    match &r {
        Ok(s) | Err(s) => println!("{s}"),
    }
    assert!(r.is_ok(), "decode attention kernels differ or Auto broke its rule");
}

#[test]
fn text_small_prefill_and_decode() {
    if !refdump::present(&["f32", "bf16"]) {
        return;
    }
    let m = Model::load(&ovis_engine::default_model_dir()).unwrap();
    let slots = Slots::new(&m.gpu, 2, 607 + MAX_TOKENS + 1).unwrap();
    // The two images have different grids: prefill separately, decode together
    // (rows of different lengths in one batch).
    let mut rows = prefill_and_check(&m, &slots, &CASES_SMALL[..1], 0, 2e-3);
    rows.extend(prefill_and_check(&m, &slots, &CASES_SMALL[1..], 1, 2e-3));
    let db = m.text.decode_buf(&m.gpu, 2, slots.cap()).unwrap();
    let (out, st) = m.text.decode(&m.gpu, &m.weights, &slots, &db, &rows).unwrap();
    println!("decode {st:?}");
    check_tokens(&CASES_SMALL, &out, "batch 2");
}

/// Full pages: prefill parity, then decode for batch sizes 1, 2, 3 and 8.
/// The prefill state is written once per page into its own slot; the
/// batch-of-8 run repeats pages in extra slots prefilled separately.
#[test]
fn text_pages_prefill_and_decode_batches() {
    if !refdump::present(&["f32", "bf16"]) {
        return;
    }
    let m = Model::load(&ovis_engine::default_model_dir()).unwrap();
    let l = case("f32", CASES_PAGES[0]).i32("input_ids").unwrap().len();
    let slots = Slots::new(&m.gpu, 8, l + MAX_TOKENS + 1).unwrap();
    // Prefill parity with all three pages in one batch.
    let rows = prefill_and_check(&m, &slots, &CASES_PAGES, 0, 3e-2);
    let rcs: Vec<RefCase> = CASES_PAGES.iter().map(|n| case("f32", n)).collect();
    let posid = rcs[0].i32("position_ids").unwrap();
    let pb = m.text.prefill_buf(&m.gpu, 1, &posid).unwrap();
    let page_of_slot = [0usize, 1, 2, 0, 1, 2, 0, 1];
    let db = m.text.decode_buf(&m.gpu, 8, slots.cap()).unwrap();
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

/// 1024^2: keeps the pages quick.
const MIXED_MAX_PIXELS: usize = 1_048_576;

/// PNG bytes of the `w` x `h` region at (`x`, `y`) of the synthetic fixture `file`.
fn crop_png(file: &str, x: u32, y: u32, w: u32, h: u32) -> Vec<u8> {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("ref/fixtures").join(file);
    let img = image::open(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    let mut out = std::io::Cursor::new(Vec::new());
    img.crop_imm(x, y, w, h).write_to(&mut out, image::ImageFormat::Png).unwrap();
    out.into_inner()
}

/// A job whose pages have four different patch grids (three pages share one,
/// not next to each other) plus an item that is not an image. Read as one
/// job, each page's tokens are exactly those it gets read alone, the bad
/// item fails alone, and with a row for every page the decode takes as
/// many steps as the longest page alone (one batched decode, not one per grid).
/// Read again with fewer rows than pages, so finished rows take the next
/// pages while others decode (continuous batching, rows of mixed grids):
/// prefill chunks of 2 with 3 decode rows; chunks of 2 with 2 rows (a chunk
/// of 2, then a chunk of 1 run on buffers sized for 2); a KV budget too
/// small for any two rows (one row); and a budget that fits two rows of the
/// longest prompt.
#[test]
fn mixed_grid_job_matches_pages_read_alone() {
    let eng = Engine::load(&ovis_engine::default_model_dir()).unwrap();
    let pages: Vec<Vec<u8>> = vec![
        crop_png("page_codes.jpg", 250, 480, 2050, 1080),
        crop_png("page_letter.jpg", 0, 0, 2545, 900),
        crop_png("page_dense.jpg", 230, 350, 1420, 2350),
        b"not an image".to_vec(),
        crop_png("page_table.jpg", 250, 520, 2050, 1080),
        crop_png("page_letter.jpg", 200, 1150, 2200, 1400),
        crop_png("page_small.jpg", 250, 480, 2050, 1080),
    ];
    let grid = |b: &[u8]| preprocess::header_dims(b).and_then(|(h, w)| Grid::checked(h, w, preprocess::MIN_PIXELS, MIXED_MAX_PIXELS)).ok();
    let grids: Vec<Option<Grid>> = pages.iter().map(|b| grid(b)).collect();
    let mut distinct: Vec<Grid> = grids.iter().flatten().copied().collect();
    distinct.sort_by_key(|g| (g.height, g.width));
    distinct.dedup();
    println!("grids {grids:?}");
    assert_eq!(distinct.len(), 4, "four distinct grids");
    assert!(grids[0] == grids[4] && grids[0] == grids[6], "three pages share a grid");
    let images = grids.iter().flatten().count();
    let base = ReadOptions { max_pixels: MIXED_MAX_PIXELS, max_tokens: 1024, ..ReadOptions::default() };
    let mut alone: Vec<Option<(Vec<i32>, usize)>> = Vec::new();
    for (i, b) in pages.iter().enumerate() {
        let (mut r, tm) = eng.read_pages_timed(&[b.as_slice()], &ReadOptions { decode_rows: 1, ..base.clone() });
        match r.remove(0) {
            Ok(p) => {
                println!("page {i} alone: {} tokens, stopped {}, {} decode steps", p.tokens.len(), p.stopped, tm.decode_steps);
                alone.push(Some((p.tokens, tm.decode_steps)));
            }
            Err(e) => {
                assert!(grids[i].is_none() && matches!(e, Error::Image(_)), "page {i} alone: {e}");
                alone.push(None);
            }
        }
    }
    let refs: Vec<&[u8]> = pages.iter().map(Vec::as_slice).collect();
    // Two rows of the longest prompt at this job's token limit.
    let longest = grids.iter().flatten().map(|g| ovis_engine::prompt::ids(g.tokens()).len()).max().unwrap();
    let two_rows = kv_bytes(2, longest + base.max_tokens + 1);
    let runs = [
        ("a row per page", ReadOptions { decode_rows: 16, ..base.clone() }, images),
        ("chunks of 2, 3 rows", ReadOptions { batch: 2, decode_rows: 3, ..base.clone() }, 3),
        ("chunks of 2, 2 rows", ReadOptions { batch: 2, decode_rows: 2, ..base.clone() }, 2),
        ("tiny KV budget", ReadOptions { batch: 2, kv_budget: 1, ..base.clone() }, 1),
        ("two-row KV budget", ReadOptions { kv_budget: two_rows, ..base.clone() }, 2),
    ];
    for (label, opts, rows) in runs {
        let (res, tm) = eng.read_pages_timed(&refs, &opts);
        println!("{label}: {} rows, {} decode steps, {} output tokens", tm.rows, tm.decode_steps, tm.out_tokens);
        assert_eq!(tm.rows, rows, "{label}: rows");
        for (i, (r, a)) in res.iter().zip(&alone).enumerate() {
            match (r, a) {
                (Ok(p), Some((want, _))) => assert_eq!(&p.tokens, want, "{label}: page {i} tokens differ from the page read alone"),
                (Err(Error::Image(_)), None) => {}
                (r, _) => panic!("{label}: page {i}: unexpected {:?}", r.as_ref().map(|p| p.tokens.len())),
            }
        }
        let steps_alone = alone.iter().flatten().map(|a| a.1);
        if rows == images {
            assert_eq!(tm.decode_steps, steps_alone.max().unwrap(), "{label}: one decode of all rows");
        } else if rows == 1 {
            assert_eq!(tm.decode_steps, steps_alone.sum::<usize>(), "{label}: one page after another");
        }
    }
}
