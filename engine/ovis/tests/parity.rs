//! Parity of the Rust/Metal engine against the mlx-vlm reference dumps.
//!
//! Needs the model (`ovis_engine::default_model_dir`) and dumps from
//! `ref/ovis_ref.py dump ... --f32` (see ARCHITECTURE.md, "Reproduce").
//! Without the dumps each test prints `SKIPPED:` with those instructions
//! (`OVIS_REQUIRE_REF=1` makes that a failure); a missing model or a dump
//! missing one case fails.
//!
//! Tolerances compare against the f32 reference (mlx-vlm with every bf16
//! parameter widened to f32), so the bound reflects only summation order and
//! transcendental differences, not bf16 rounding. The bf16 production path's
//! own distance from f32 is printed for context.

use std::path::{Path, PathBuf};

use ovis_engine::preprocess::{self, Grid, PATCH_DIM, Rgb8};
use ovis_engine::refdump::{self, RefCase, diff};
use ovis_engine::vision::Precision;
use ovis_engine::{Model, prompt, vision};

const CASES_SMALL: [&str; 4] = ["upright_png", "rotated_png", "upright_jpg", "rotated_jpg"];
const CASES_PAGES: [&str; 3] = ["page_letter_jpg", "page_dense_jpg", "page_codes_jpg"];

fn case(variant: &str, name: &str) -> RefCase {
    let dir = refdump::ref_root().join(variant).join(name);
    RefCase::open(&dir).unwrap_or_else(|e| panic!("reference dump missing ({e}); run engine/ovis/ref/ovis_ref.py dump --f32 (ARCHITECTURE.md, Reproduce)"))
}

fn image_path(file: &str) -> PathBuf {
    let here = Path::new(env!("CARGO_MANIFEST_DIR"));
    for dir in [here.join("ref/fixtures"), here.join("../../tests/fixtures/vision")] {
        let p = dir.join(file);
        if p.exists() {
            return p;
        }
    }
    panic!("fixture {file} not found");
}

/// T=0 half of the reference `[patches, 1536]` (C, T, H, W) pixel layout,
/// re-laid as `[patches, 768]` (C, H, W).
fn ref_pixels_t0(rc: &RefCase) -> Vec<f32> {
    let pv = rc.f32("pixel_values").unwrap();
    let n = rc.shape("pixel_values").unwrap()[0];
    let mut out = vec![0f32; n * PATCH_DIM];
    for p in 0..n {
        for c in 0..3 {
            let src = &pv[p * 1536 + c * 512..][..256];
            out[p * PATCH_DIM + c * 256..][..256].copy_from_slice(src);
        }
    }
    out
}

fn grid_of(rc: &RefCase) -> Grid {
    Grid { height: rc.index.grid_thw[1], width: rc.index.grid_thw[2] }
}

fn check(stage: &str, name: &str, got: &[f32], want: &[f32], tol_rel: f32) {
    let d = diff(got, want);
    println!("{name:16} {stage:12} max_abs {:.3e}  max_abs/ref_max {:.3e}  rms {:.3e}  (ref_max {:.3e})", d.max_abs, d.max_rel_to_scale, d.rms, d.ref_max);
    assert!(d.max_rel_to_scale <= tol_rel, "{name} {stage}: {d:?} exceeds {tol_rel}");
}

#[test]
fn preprocessing_matches_reference() {
    if !refdump::present(&["f32"]) {
        return;
    }
    for name in CASES_SMALL.iter().chain(&CASES_PAGES) {
        let rc = case("f32", name);
        let bytes = std::fs::read(image_path(&rc.index.image)).unwrap();
        let img = Rgb8::decode(&bytes).unwrap();
        assert_eq!([img.height, img.width], rc.index.orig_hw);
        let grid = Grid::for_image(img.height, img.width, rc.index.min_pixels, rc.index.max_pixels);
        assert_eq!(grid, grid_of(&rc), "{name}: grid");
        let mut px = vec![0f32; grid.patches() * PATCH_DIM];
        preprocess::patchify(&img, grid, &mut px);
        let want = ref_pixels_t0(&rc);
        let d = diff(&px, &want);
        let mismatched = px.iter().zip(&want).filter(|(a, b)| a != b).count();
        println!("{name:16} pixels       max_abs {:.3e}  mismatched {mismatched}/{}", d.max_abs, px.len());
        // PNG decode is exact, so the resize must be bit-exact. JPEG decoders
        // (zune-jpeg here, libjpeg-turbo in Pillow) may differ by a level or two.
        if rc.index.image.ends_with(".png") {
            assert_eq!(mismatched, 0, "{name}: resize not bit-exact");
        } else {
            assert!(d.max_abs <= 8.0 / 255.0 * 2.0, "{name}: JPEG pixels differ by {}", d.max_abs);
        }
        // Prompt ids and MRoPE positions for this grid.
        let ids = prompt::ids(grid.tokens());
        assert_eq!(ids, rc.i32("input_ids").unwrap(), "{name}: prompt ids");
        let (pos, delta) = prompt::mrope_positions(grid.height / 2, grid.width / 2);
        assert_eq!(pos.concat(), rc.i32("position_ids").unwrap(), "{name}: positions");
        assert_eq!(delta, rc.index.rope_delta, "{name}: rope delta");
    }
}

/// `tol` bounds the encoder output and embeddings; `tol_hidden` bounds the
/// pre-merger residual stream, whose few outlier channels (|x| ~ 3e3) carry
/// most of the absolute error before the merger LayerNorm rescales them.
fn run_vision(m: &mut Model, names: &[&str], precision: Precision, tol: f32, tol_hidden: f32) {
    m.vision.precision = precision;
    println!("--- {precision:?}, batch of {}", names.len());
    let rcs: Vec<RefCase> = names.iter().map(|n| case("f32", n)).collect();
    let grid = grid_of(&rcs[0]);
    assert!(rcs.iter().all(|r| grid_of(r) == grid), "batch must share one grid");
    // Feed the reference pixels so each stage is checked in isolation.
    let pixels: Vec<f32> = rcs.iter().flat_map(ref_pixels_t0).collect();
    let vb = m.vision.batch(&m.gpu, grid, rcs.len()).unwrap();
    let mut cap = vision::Capture::default();
    m.vision.encode(&m.gpu, &m.weights, &vb, &pixels, Some(&mut cap)).unwrap();
    let toks = m.vision.read_tokens(&vb);
    let ids = prompt::ids(grid.tokens());
    let (emb, _) = m.vision.embed(&m.gpu, &m.weights, &vb, &ids, prompt::PREFIX.len()).unwrap();
    let (n, t, l) = (grid.patches(), grid.tokens(), ids.len());
    for (b, (rc, name)) in rcs.iter().zip(names).enumerate() {
        let page = |v: &[f32], len: usize| v[b * len..(b + 1) * len].to_vec();
        check("patch_embed", name, &page(&cap.patch_embed, n * 768), &rc.f32("patch_embed").unwrap(), tol);
        check("block0", name, &page(&cap.block0, n * 768), &rc.f32("block0").unwrap(), tol);
        check("blocks_out", name, &page(&cap.blocks_out, n * 768), &rc.f32("blocks_out").unwrap(), tol_hidden);
        let vis = page(&toks, t * 1024);
        check("vision_out", name, &vis, &rc.f32("vision_out").unwrap(), tol);
        check("inputs_embeds", name, &page(&emb, l * 1024), &rc.f32("inputs_embeds").unwrap(), tol);
        // Context: how far the bf16 production path is from the f32 reference.
        let bf = case("bf16", name);
        let d = diff(&bf.f32("vision_out").unwrap(), &rc.f32("vision_out").unwrap());
        println!("{name:16} (mlx bf16 vs f32 vision_out: max_abs/ref_max {:.3e}, rms {:.3e})", d.max_rel_to_scale, d.rms);
        let d = diff(&vis, &bf.f32("vision_out").unwrap());
        println!("{name:16} (engine vs mlx bf16 vision_out: max_abs/ref_max {:.3e}, rms {:.3e})", d.max_rel_to_scale, d.rms);
    }
}

// Tolerances on max|engine - f32 ref| / max|f32 ref| per stage. For scale:
// mlx-vlm's own bf16 production path sits at 5e-2 .. 1.7e-1 on vision_out
// (rms 2.8e-3 .. 4.1e-3). The mixed (f16 operand) path measured up to
// 1.6e-2 on vision_out (one outlier element; rms 1.7e-4 .. 2.2e-4).
// End-to-end token identity is checked by `ovis_ref.py crossdecode`.
const TOL_F32: f32 = 2e-3;
const TOL_MIXED: f32 = 3e-2;
const TOL_MIXED_HIDDEN: f32 = 6e-2;

#[test]
fn vision_small_matches_reference() {
    if !refdump::present(&["f32", "bf16"]) {
        return;
    }
    let mut m = Model::load(&ovis_engine::default_model_dir()).unwrap();
    for name in CASES_SMALL {
        run_vision(&mut m, &[name], Precision::F32, TOL_F32, TOL_F32);
        run_vision(&mut m, &[name], Precision::Mixed, TOL_MIXED, TOL_MIXED_HIDDEN);
    }
}

#[test]
fn vision_full_pages_batched_match_reference() {
    if !refdump::present(&["f32", "bf16"]) {
        return;
    }
    let mut m = Model::load(&ovis_engine::default_model_dir()).unwrap();
    // Three 2545x3328 pages in one batch (31824 patches each).
    run_vision(&mut m, &CASES_PAGES, Precision::Mixed, TOL_MIXED, TOL_MIXED_HIDDEN);
    run_vision(&mut m, &CASES_PAGES, Precision::F32, TOL_F32, TOL_F32);
}
