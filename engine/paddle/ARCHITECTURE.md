# PaddleOCR-VL 1.8 engine (Rust + Metal)

A from-scratch inference engine for one job: greedy OCR of many block crops
of scanned pages with the fixed prompt `OCR:`, the whole batch at once, on an
Apple-silicon GPU (developed and measured on an M3 Max). Licence
GPL-3.0-or-later (`LICENSE`): the Metal compute wrapper in `src/sys.rs` and
the argmax kernels in `src/text.metal` are adapted from erisinky
(https://github.com/Eriskii/erisinky, GPL-3.0-or-later), and several other
techniques follow it. `scand` runs the engine as a separate process over a
pipe (`paddle-serve`) and links none of its code. Other credits are in the
repository's `NOTICE`.

Model: `mlx-community/PaddleOCR-VL-1.8-8bit` at the revision pinned in the
repository's `models.json`, by default from scand's model folder
(`~/Library/Application Support/scand/models/paddle`, which `./install.sh`
provisions; `PADDLE_MODEL_DIR` or `--model-dir` names another), read-only,
mapped in place. The pinned files (`config.json`, `preprocessor_config.json`,
`tokenizer.json`, `model.safetensors`) are opened once and everything is read
and mapped from those descriptors; in scand's model folder each descriptor is
first checked against what the install verified (scand's `src/models/pin.rs`,
compiled in as `pin` by `#[path]`; a changed file is refused, naming
`./install.sh`). 0.9 B parameters: a SigLIP-style vision tower (27 layers), a
2x2 patch-merging projector, and an ERNIE-4.5-0.3B-style decoder (18 layers).

## 1. Forward pass, exactly as implemented

All activations are bf16 between kernels; every kernel accumulates in f32.
Rounding points match MLX 0.32.5 / mlx-vlm 0.8.3 (section 3), because the
parity target is mlx-vlm's greedy output.

### 1.1 Preprocessing (CPU, `src/preprocess.rs`), bit-exact with mlx-vlm

1. Decode the crop to 8-bit RGB. PNG: the `png` crate (grey, grey with alpha,
   palette and RGBA expanded to RGB with alpha dropped, as Pillow's
   `convert("RGB")` does; bit-exact with Pillow on the fixtures). JPEG:
   `zune-jpeg` 0.5 (pure Rust, NEON; no C library to build or link). It is not
   bit-identical to Pillow's libjpeg-turbo: on the two JPEG fixtures 0.23% and
   0.18% of RGB samples differ, by 1 at most; greedy tokens are identical on
   both. Binary PPM (P6, maxval 255) is accepted for tests.
   Before any pixel buffer is allocated, the size the header declares (PNG
   IHDR, JPEG SOF, PPM header; the width and height of an RGB8 crop) must
   pass `check_source_dims`: no zero side, no side above 40,000 px, at most
   250,000,000 pixels, all products checked. Otherwise the crop fails alone as
   `ReadError::Image` (`image is WxH px: a side above 40000 px` / `... more
   than 250000000 pixels`). zune-jpeg's own 16,384 px side limit is lifted to
   the format's 65,535 so that this check alone decides.
2. `smart_resize(h, w)` with factor 28 (patch 14 x merge 2): `h' =
   round(h/28)*28`, `w'` likewise (Python round, half to even); if `h'*w' >
   max_pixels = 1003520` (= 1280*28*28) scale down by `beta = sqrt(h*w /
   max_pixels)` with floor, at least one 28 px cell per side; then, in a
   separate step, if `< min_pixels = 112896` (= 144*28*28, from
   `preprocessor_config.json`) scale up with ceil. The second step also runs
   after the cap, so a lowered `max_pixels` (`pixel_scale`, `--scale`,
   `--max-pixels`) never takes a crop below `min_pixels`; if `min_pixels >
   max_pixels`, `min_pixels` wins. This differs from the model's own
   `smart_resize` (`image_processing_paddleocr_vl.py`; mlx-vlm's
   `processing_paddleocr_vl.py` is the same) only where that one fails or is
   given a lowered cap: the original can give a zero side for an extreme
   aspect ratio, and applies `min_pixels` only when the cap did not. A unit
   test sweeps sizes from 1 to 40,000 px at the model's bounds and finds the
   same sizes wherever the original has no zero side.
   `target_size` (used by planning and `preprocess`) returns an error, never a
   panic, for a source outside step 1's limits, an aspect ratio the processor
   rejects (after a side under 28 px is stretched to 28, `max(h, w) / min(h,
   w) > 200` is refused: `aspect ratio above 200:1`), a target side above
   65,536 or area above 2^26 pixels, and a pixel buffer whose length is not
   `3*w*h`; the crop then fails alone as `ReadError::Image`. Within 200:1 and
   with `max_pixels >= 200*28^2 = 156,800` the cap never needs the one-cell
   floor, so the target never exceeds `max_pixels`; a `pixel_scale` cap may
   be raised back towards `min_pixels`, and each side is rounded up to a cell,
   so the target can exceed `min_pixels` by about 28 px times the sum of its
   sides, which with `min_pixels <= 112896` stays far below 1003520. Unit
   tests sweep sizes around 200:1 against a port of the processor and check
   every accepted target against `max_pixels`.
3. Resize with Pillow 13 BICUBIC on 8-bit RGB (`Image.resize`, reducing_gap
   none): separable passes with fixed-point coefficients (PRECISION_BITS 22,
   support 2 x scale), u8 clamp after each pass. Pass order follows Pillow 13:
   horizontal first unless `dy > 0 && dy > 2*dx` (pixels removed vertically
   more than twice the horizontal). The order changes the rounding, so it
   matters for bit-exactness.
4. `x/255`, then `(x - 0.5)/0.5` in f64, to f32, to bf16 (a 256-entry table).
5. Cut into 14x14 patches in raster order of the patch grid (gh x gw), each
   flattened as [14][14][3] (HWC; the patch-embedding weight is OHWI).

### 1.2 Vision tower (`src/vision.rs`, `src/kernels.metal`)

All crops of a batch are packed into one T x 1152 activation (T = total
patches, no padding). Attention is restricted to each crop's own rows.

1. Patch embedding: GEMM [T,588] x [1152,588]^T (bf16 weight), round, + bias,
   round.
2. Position embedding: the quantised 27x27x1152 table, bilinearly resized to
   the crop grid (PyTorch `align_corners=False`, source coordinate clamped at
   0; section 8 says why not mlx-vlm's variant), added in place.
3. 27 x encoder layer:
   - `hn = LayerNorm(h)` (eps 1e-6)
   - `qkv = hn W_qkv^T + b` (q8 GEMM, [T,3456] = 3 x 16 heads x 72)
   - 2D RoPE on q and k: head_dim/2 = 36 frequencies split 18 for the patch
     row and 18 for the patch column, theta 10000, rotate-half pairing
     d <-> d+36.
   - attention per crop, per head: softmax(q k^T / sqrt(72)) v, bidirectional
   - `h = h + (att W_o^T + b)`
   - `hn = LayerNorm(h)`
   - `ff = gelu_tanh(hn W_fc1^T + b)` ([T,4304])
   - `h = h + (ff W_fc2^T + b)` (fc2 is a dense bf16 weight: 4304 is not a
     multiple of the group size 64, so the 8-bit export left it unquantised)
4. `post_layernorm` (eps 1e-6).

### 1.3 Projector

1. `pre_norm` LayerNorm(1152), eps 1e-5.
2. 2x2 merge in raster order of the merged grid (gh/2 x gw/2): concatenate
   patches (0,0), (0,1), (1,0), (1,1) -> 4608.
3. `linear_1` 4608 -> 4608 + bias, exact (erf) GELU, `linear_2` 4608 -> 1024
   + bias. Output: one 1024-vector per image token.

### 1.4 Prompt (no chat template at run time)

Token ids, fixed for our prompt (`src/tokenizer.rs`, checked against the
reference tokenisation):

```
PREFIX = [100273, 2969, 93963, 93919, 101305]    "<|begin_of_sentence|>User: <|IMAGE_START|>"
IMAGE  = 100295 x (gh/2 * gw/2)                  "<|IMAGE_PLACEHOLDER|>"
SUFFIX = [101306, 93972, 2497, 93963, 23, 92267, 93963, 23]   "<|IMAGE_END|>OCR:\nAssistant:\n"
EOS    = 2
```

Image-token rows of the input embedding are replaced by the projector output.

Multimodal RoPE positions (t, h, w) per token: prefix token i -> (i, i, i);
image token at merged (r, c) -> (5, 5 + r, 5 + c); suffix token j ->
(s + j) x 3 with `s = 5 + max(gh/2, gw/2)`; generated token n -> (p + n) x 3
with `p = s + 8` (= max prompt position + 1; mlx-vlm's `rope_deltas`).

### 1.5 Decoder

18 x layer (hidden 1024, 16 query heads, 2 KV heads, head_dim 128):

- `hn = RMSNorm(h)` (eps 1e-5)
- `q, k, v = hn W_q^T, hn W_k^T, hn W_v^T` (no biases; q [.,2048], k, v [.,256])
- MRoPE on q, k: theta 500000, 64 frequencies `1/theta^(2j/128)`; section
  [16, 24, 24]: frequency j < 16 uses t, 16..39 uses h, 40..63 uses w;
  half-split pairing d <-> d+64; cos and sin rounded to bf16, rotation in f32.
- causal attention per sequence, GQA (query head h reads KV head h/8),
  scale 1/sqrt(128)
- `h = h + att W_o^T`
- `hn = RMSNorm(h)`; `h = h + W_down (silu(hn W_gate^T) * (hn W_up^T))`

Then final RMSNorm, `lm_head` (untied, q8 [103424, 1024]), argmax (first index
on ties). Greedy until EOS or 512 new tokens.

## 2. Tensors

All from `model.safetensors` (1,088,866,630 bytes; header 107,606 bytes, so
the data region starts at byte 107,614, which is 2 mod 4; every tensor's
start is 2 mod 4, so kernels use only u8/u16 loads on weights).

Quantised ("q8") = MLX affine 8-bit, group 64: `weight` U32 [out, in/4]
(byte j of a row is element j), `scales` and `biases` BF16 [out, in/64];
element = `scale * q + bias`.

| tensor | dtype / format | shape | count | bytes |
|---|---|---|---|---|
| visual.embeddings.patch_embedding.weight | BF16 (OHWI) | [1152,14,14,3] | 1 | 1.35 MB |
| visual.embeddings.patch_embedding.bias | BF16 | [1152] | 1 | |
| visual.embeddings.position_embedding | q8 | [729,1152] | 1 | 0.90 MB |
| visual.layers.N.layer_norm{1,2}.{weight,bias} | BF16 | [1152] | 27 | |
| visual.layers.N.self_attn.qkv | q8 + BF16 bias | [3456,1152] | 27 | 114 MB |
| visual.layers.N.self_attn.out_proj | q8 + BF16 bias | [1152,1152] | 27 | 38 MB |
| visual.layers.N.mlp.fc1 | q8 + BF16 bias | [4304,1152] | 27 | 142 MB |
| visual.layers.N.mlp.fc2.weight | BF16 dense | [1152,4304] | 27 | 268 MB |
| visual.post_layernorm | BF16 | [1152] | 1 | |
| visual.projector.pre_norm | BF16 | [1152] | 1 | |
| visual.projector.linear_1 | q8 + BF16 bias | [4608,4608] | 1 | 22.6 MB |
| visual.projector.linear_2 | q8 + BF16 bias | [1024,4608] | 1 | 5.0 MB |
| language_model.model.embed_tokens | q8 | [103424,1024] | 1 | 112.5 MB |
| layers.N.input_layernorm / post_attention_layernorm | BF16 | [1024] | 18 | |
| layers.N.self_attn.q_proj | q8 | [2048,1024] | 18 | 40 MB |
| layers.N.self_attn.k_proj, v_proj | q8 | [256,1024] | 18 each | 5 MB each |
| layers.N.self_attn.o_proj | q8 | [1024,2048] | 18 | 40 MB |
| layers.N.mlp.gate_proj, up_proj | q8 | [3072,1024] | 18 each | 60 MB each |
| layers.N.mlp.down_proj | q8 | [1024,3072] | 18 | 60 MB |
| language_model.model.norm | BF16 | [1024] | 1 | |
| language_model.lm_head | q8 | [103424,1024] | 1 | 112.5 MB |

Totals: vision + projector 593 MB, decoder 496 MB (of which embed_tokens
112.5 MB is only gathered, never streamed). One decode step streams the 18
layers (271 MB) plus `lm_head` (112.5 MB) = 383 MB.

GPU buffers per batch (bf16), which `Vision::bytes_for` and `Text::bytes_for`
add up for the memory plan: vision 2 x T x 1152 (h, hn) + T x 3456 (qkv) +
T x 1152 (att) + T x 4304 (ff), about 29 KB per patch in all; decoder KV cache
18 layers x 2 x 256 values per token slot (18 KB per slot); the engine
reserves `prompt + reserve` slots per sequence (section 6).

## 3. Numerics that must match MLX for token-exact output

Each rule below was checked against MLX with 0 mismatches unless noted:

- Quantised GEMM with many rows (MLX `qmm`): each weight is dequantised to
  bf16 (`bf16(s*q + b)`) before the multiply; output rounded to bf16, then
  bias added and rounded again (QuantizedLinear). Dense Linear with bias
  (fc2) is `addmm`: one rounding.
- Quantised GEMV (MLX `qmv`, decode): per group `s * sum(x*q) + b * sum(x)`
  in f32, no weight rounding. The engine uses the qmm form for prefill and
  the qmv form for decode, as mlx-vlm does.
- Conv (patch embedding): output rounded, then bias added.
- `mx.dequantize` (embedding gather, position table): one rounding.
- LayerNorm and RMSNorm: statistics in f32; the normalised value is rounded
  to bf16 before the affine weight (`bf16(bf16(x_hat) * w + b)`).
- SwiGLU: every bf16 op rounded: `e = bf(exp|g|)`, `y = bf(1/bf(1+e))`,
  `sig = g<0 ? y : bf(1-y)`, `out = bf(bf(g*sig)*u)`.
- GELU: tanh form in the vision MLP, erf form in the projector.
- Text RoPE: cos/sin arrays in bf16, rotation computed in f32.
- argmax over bf16 logits, first index on ties.

The vision tower is not bit-exact (accumulation order differs) and need not
be: mlx-vlm's own bf16 run differs from its f32 run by relative RMS 0.01 to
0.08 at the vision output (worst-row cosine down to 0.72 on near-blank
patches). The engine's difference from mlx-vlm is inside that band, and
greedy tokens match exactly (section 6, Parity).

## 4. Token counts

Patches = gh x gw after `smart_resize`; image tokens = patches / 4; prompt
length = image tokens + 13. The committed inputs in `ref/inputs`:

| input (w x h) | resized (w x h) | patch grid | patches | image tokens |
|---|---|---|---|---|
| `word.png` "Total:" 124 x 64 | 476 x 252 (`min_pixels` upscale) | 18 x 34 | 612 | 153 |
| `line.png` 1577 x 73 | 1568 x 84 | 6 x 112 | 672 | 168 |
| `small_print.png` 1651 x 51 | 1932 x 84 (upscaled) | 6 x 138 | 828 | 207 |
| `paragraph.png` 1230 x 272 | 1232 x 280 | 20 x 88 | 1760 | 440 |
| a whole 300 dpi page, 2545 x 3328 | 868 x 1120 (`max_pixels` cap) | 80 x 62 | 4960 | 1240 |

`min_pixels` inflates small crops: the 124 x 64 word becomes 612 patches,
where its native size would be about 9 x 5. `max_pixels` caps a whole page at
about 1,003,520 pixels, a downscale of about 2.9x by area, which is why a
whole page (4960 patches) is cheaper than its own blocks read near native
300 dpi.

## 5. FLOPs per phase

Vision linear layers per patch per layer: qkv 7.96 M, out 2.65 M, fc1 9.92 M,
fc2 9.92 M = 30.45 M; x 27 = 822 MFLOP per patch (+1.35 M patch embedding).
Vision attention per crop: 4 x N^2 x 1152 per layer x 27 (N = crop patches).
Projector: 51.9 MFLOP per image token (13 MFLOP per patch).
Decoder: 2 x 255 M = 0.51 GFLOP per prompt token (`lm_head` only for the last
row), plus causal attention; decode 2 x 361 M = 0.72 GFLOP per new token,
streaming 383 MB of weights per step.

The vision tower is compute-bound and dominates; decode is bandwidth-bound
(about 1 ms per step at the chip's nominal 400 GB/s is the floor, whatever the
batch size up to a few dozen rows).

## 6. The Rust crate

Layout:

- `src/lib.rs`: `Engine` (loads the model from the opened, pin-checked files:
  config, Metal pipelines, weights, vision, decoder, tokenizer), the kernel
  list and `default_model_dir`.
- `src/api.rs`: the public entry point `read_crops` (below).
- `src/sys.rs`: the only `unsafe` module: mmap (read-only, shared, 16 KiB
  pages), Metal device, two command queues, pipelines (objc2-metal), no-copy
  buffer over the mmap, shared buffers, command batches (serial or
  concurrent-dispatch encoders with explicit buffer barriers; commit now, wait
  later), the profiling hooks (`PADDLE_PROFILE`, "Per-kernel profile").
- `src/profile.rs`: profiling records and reports (safe code).
- `src/weights.rs`: safetensors header parse, tensor lookup, q8/bf16 linear
  descriptors (byte offsets into the one mapped buffer).
- `src/config.rs`: `config.json` + `preprocessor_config.json`, with the shapes
  the kernels hard-code checked.
- `src/preprocess.rs`: smart_resize, Pillow-exact bicubic, normalise, patches.
- `src/vision.rs` + `src/kernels.metal`: vision tower and projector for a
  packed batch of crops; one command buffer per layer.
- `src/text.rs` + `src/text.metal`: decoder: packed prefill of all prompts
  (per-sequence causal attention, no padding), batched greedy decode of all
  unfinished rows with per-row EOS stop and compaction, only token ids read
  back per step.
- `src/tokenizer.rs`: decode-only (byte fallback, special tokens skipped).
- `src/num.rs`: bf16 helpers and comparisons; `src/reference.rs`: reader of
  the reference dumps the parity tests use.
- `src/serve.rs`: the server protocol (frames, limits, request validation,
  reply builders, model hash, stdin watcher, GPU-free request loop);
  `src/bin/paddle-serve.rs`: the long-lived server binary that wires the loop
  to a loaded `Engine` (section "Server protocol" below).
- `src/bin/paddle-read.rs`: command-line front end of `read_crops` (text and
  per-phase timings; `--truth` scores against `.txt` ground truth);
  `src/bin/bench.rs`: per-phase timings against reference dumps, GEMM and GEMV
  micro-benchmarks, profile reports.
- Tests: `tests/parity.rs`, `tests/serve_protocol.rs` (GPU-free),
  `tests/serve_gpu.rs` (spawns the binary).

Kernels: tiled GEMM (64x64x32, bf16 threadgroup tiles, simdgroup 8x8 MMA,
fused bias/GELU/residual epilogue; q8 weights dequantised in the tile load);
flash attention for the vision tower (64 queries x 1 head per threadgroup,
per-crop key range); causal prefill attention (GQA, 32 queries x 1 head per
threadgroup); split-key decode attention (64-key chunks + merge pass); q8 GEMV
for decode in two forms with identical arithmetic: one output per simdgroup
(`qmv1_1` to `qmv32_1`, used for 1-2 rows) and 4 outputs x 4 rows per
simdgroup (`qmvb4_4`, used for 3+ rows, so each weight load serves 4 rows);
fused `lm_head` + argmax (`head_argmax*` writes one best value and index per
threadgroup, `argmax_partials` reduces them, so the 103k-wide logits never
reach memory); RMSNorm/LayerNorm; RoPE kernels; `copy16` for KV relocation.
The kernel source is compiled at load.

### Public API (`src/api.rs`)

```rust
pub fn read_crops(crops: &[Crop], opts: &ReadOptions) -> Vec<Result<String, ReadError>>;
impl Engine { pub fn read_crops(&self, crops: &[Crop], opts: &ReadOptions) -> Vec<Result<String, ReadError>>; }
pub struct Crop { pub image: CropImage, pub max_tokens: Option<usize> }
pub enum CropImage { Encoded(Vec<u8>), Rgb8 { width, height, data } }
pub enum ReadError { Image(String), Truncated { text: String }, Engine(String) }
```

The free function loads the engine from the default model folder and reads one
job (if the load fails, every crop gets `ReadError::Engine`);
`Engine::read_crops` reuses a loaded engine; `read_crops_with_stats` also
returns per-phase times. Results come back in input order, one per crop; a
crop whose bytes do not decode, or whose size is outside the limits of
section 1.1, gets `ReadError::Image` and the rest are read.

`ReadOptions`: `memory_budget` (default 8 GiB), `max_batch_crops` (64),
`overlap` (true), `decode` (`DecodeOpts`: `cap` 512, `concurrent` true,
`fused_head` true), `min_pixels` and `max_pixels` (override the model's
resize bounds), `pixel_scale` (caps each crop at `scale^2` of its own pixel
count, so 2/3 reads 300 dpi text as if scanned at 200 dpi; `min_pixels` still
applies after the cap, so a small crop keeps the size it gets without a scale),
`threads` (0: all cores).

- **Length hint and truncation rule.** `max_tokens` only sizes the crop's KV
  cache region (`min(h + h/4 + 8, 512)` slots after the prompt; 512 without a
  hint) and orders crops into batches. It never stops generation: a crop that
  reaches its region's end before end-of-sequence gets a larger region
  (`min(max(2r, r + 32), 512)`; the cache buffer grows by 25% or more if
  needed, old contents copied on the GPU), so its tokens are identical with
  any hint. Generation stops at end-of-sequence or at 512 new tokens (the
  model's limit). A crop that reaches 512 without end-of-sequence returns
  `ReadError::Truncated { text }` with the text read so far: never a silent
  cut. `paddle-serve` passes no hint, so each crop reserves 512 slots (9.4 MB).
- **Batches and memory budget.** `memory_budget` bounds the mapped weights
  (1.09 GB) plus the buffers of the batches in flight (vision activations,
  prompt activations, KV cache). Crops are sorted by KV reservation, longest
  first, and packed into batches of at most `max_batch_crops` within
  `(budget - weights - 64 MB) / 2` (two batches are alive while overlapping;
  `/ 1` without overlap). Vision activations dominate (about 29 KB per patch),
  then KV (18 KB per slot). Sorting puts crops of similar length together, so
  short batches finish early.
- **Overlap.** Batch k+1's vision runs on the second command queue while
  batch k decodes on the main queue; batch k+2 is decoded and preprocessed on
  CPU threads meanwhile. `overlap: false` runs the phases one after another.
- **Determinism.** Every kernel computes each crop's rows without reading
  other rows (attention ranges are per crop; GEMM, GEMV and norms are row
  independent with a fixed summation order), so a crop's tokens do not depend
  on its batch. Tested: each crop alone, the batch reversed, batches of 2 and
  3 with and without overlap, a hint of 1 (forces regrowth), serial or
  concurrent encoder, fused or unfused `lm_head`: tokens identical in all.

### Parity (tests/parity.rs; every crop of a set in ONE batch)

Reference: `ref/dump_reference.py` (mlx-vlm 0.8.3 with PyTorch-style
position interpolation). Three input sets: the 8 committed crops (6 in
`ref/inputs` and the 2 PNG fixtures in `tests/fixtures/vision` at the
repository root); 12 synthetic letter blocks (`ref/render_letter.sh`: generic
prose in Times New Roman cut to the block geometry of
`tests/fixtures/layout/letter.txt`, 14528 patches); and the 2 JPEG fixtures
(upright, rotated). Worst values measured on the three sets:

| stage | gate | worst measured |
|---|---|---|
| pixel values | PNG bit-exact; JPEG under 1% of values | PNG 0 mismatches; JPEG 0.23% |
| prompt ids, detokenised text | exact | equal |
| patch + position embedding | rel-RMS <= 0.001, mean row cosine >= 0.99999 | 0.0004 |
| vision layer 0 | rel-RMS <= 0.01, mean cosine >= 0.9999 | 0.0025 |
| vision output | rel-RMS <= 0.11, mean cosine >= 0.99 | 0.094 |
| projector output | rel-RMS <= 0.15, mean cosine >= 0.98 | 0.142 (cosine >= 0.987) |
| first-step logits | reported | rel-RMS 0.041, max abs 0.31 |
| greedy tokens | identical | 857/857 tokens, all 22 crops exact |

The vision tolerance is set by MLX's own bf16 noise: on the same inputs,
mlx-vlm in bf16 differs from mlx-vlm in f32 by rel-RMS 0.011-0.077 at the
vision output and 0.015-0.100 at the projector. The engine differs from both
by about the same amount in another direction, so engine vs mlx-vlm bf16 can
reach about sqrt(2) times that (0.142 at the projector on letter block 9); the
gates are set there. Worst-row cosine is reported but not gated: near-blank
background patches amplify rounding through LayerNorm (worst rows 0.71-0.99,
in both the engine-vs-MLX and the MLX bf16-vs-f32 comparison). The decoder
matches more tightly because its GEMV copies MLX's lane partition and
summation order. The other parity tests: the fixed prompt ids equal the
reference tokenisation; decode variants (serial/concurrent encoder,
fused/unfused head, a KV reservation that forces regrowth, each crop alone,
reversed batch) change no token; the public API on encoded and raw crops, bad
crops failing alone, and unusable sizes failing as image errors; a decode cap
marks the crop truncated.

### Timings

Figures are for the 12-block synthetic letter page (14,528 patches, 553 new
tokens, 260 decode steps), measured on an M3 Max with a quiet GPU, as the
minimum of 5 runs after a warm-up and an idle gap, with the kernels in this
tree. Other GPU work slows the engine by 1.3 to 20 times at random; compare
figures only with others taken the same way. Sustained load also slows the
vision GPU time by 5-10% after about a minute (decode, bandwidth-bound,
hardly changes).

| phase | GPU seconds (profiling off) |
|---|---|
| vision + projector | 1.73 |
| prefill | 0.23 |
| decode | 0.70 |

Vision + projector is about as fast as mlx-vlm's on the same 12-block
geometry (1.70 s against 1.82 s). The engine's gains over mlx-vlm come from
batching: one packed prefill and one decode step per token position for the
whole batch instead of one crop after another, with the next batch's vision
running during the current batch's decode. With one crop there is nothing to
batch, so the engine has no advantage on a single sequence.

### Per-kernel profile

**Method.** Apple GPUs sample counters only at stage (pass) boundaries:
`supportsCounterSampling` is true for `MTLCounterSamplingPointAtStageBoundary`
and false for the dispatch, draw, tile and blit points, and the only counter
set is `timestamp`. Per-dispatch timestamps inside one compute pass are
therefore not available through the Metal 3 API. `src/profile.rs` and the
hooks in `src/sys.rs` give two levels, selected by the environment variable
`PADDLE_PROFILE`, read when the engine loads:

- `PADDLE_PROFILE=cb`: the command-buffer timeline only (creation, commit,
  `GPUStartTime`/`GPUEndTime`, CPU blocked in waits, readback and upload
  time). Encoding is unchanged.
- `PADDLE_PROFILE=1` (any value other than empty, `cb`, `0`, `off`): also
  every dispatch. Each dispatch gets its own compute pass in the same command
  buffer, with start and end timestamps written to an `MTLCounterSampleBuffer`
  and resolved after the wait. The resolved values are nanoseconds of mach
  uptime, the clock of `GPUStartTime`.
- Unset, empty, `0` or `off`: nothing is recorded; each hook is one branch on
  an `Option`.

`bench` prints the reports (per page, warm-up excluded) and writes the
timeline as CSV to the file named by `PADDLE_PROFILE_TRACE`. Every dispatch
carries a tag `phase.class` (`b.tag(...)` in `vision.rs` and `text.rs`). Metal
orders passes only where they share a written buffer, so independent passes
(q/k/v, gate/up) can overlap; the "GPU s" columns below split overlapping time
evenly between the passes active at each instant, so the classes of a phase
add up to the union of its spans.

**Distortion.** The kernel level leaves vision and prefill unchanged to
within noise, but the extra passes add about 6 us each between dispatches and
serialise the concurrent encoder: decode takes 1.12 s instead of 0.70 s at the
12-block page, and the union of its spans is 8% above the unprofiled GPU time
with small kernels overstated. The decode rows below are therefore shares of
the kernel-level run, and seconds are the shares times the unprofiled 0.703 s.
Tokens are identical at every level.

**Vision, 12 letter blocks** (N = 14528 patches, sum of n^2 over crops =
34.17 M; GEMM FLOP = 2 x N x K x N_out x 27 layers; attention FLOP =
4 x sum(n^2) x 1152 x 27):

| class | calls/page | GPU s/page | share | FLOP/page | TFLOP/s |
|---|---|---|---|---|---|
| attention (`attn_vision`) | 27 | 0.540 | 31.2% | 4.25 T | 7.9 |
| fc1 + GELU (q8) | 27 | 0.380 | 22.0% | 3.89 T (K 1152, N 4304) | 10.2 |
| fc2 (bf16) | 27 | 0.352 | 20.4% | 3.89 T (K 4304, N 1152) | 11.0 |
| qkv (q8) | 27 | 0.300 | 17.4% | 3.12 T (N 3456) | 10.4 |
| out_proj (q8) | 27 | 0.100 | 5.8% | 1.04 T | 10.4 |
| RoPE | 27 | 0.017 | 1.0% | | |
| projector linear1 + GELU | 1 | 0.015 | 0.8% | 0.154 T | 10.6 |
| LayerNorm x 2 | 54 | 0.014 | 0.8% | | |
| projector linear2 | 1 | 0.003 | 0.2% | 0.034 T | 10.1 |
| patch embed, position add, post-LN, projector norm, 2x2 merge | 5 | 0.004-0.008 | 0.4% | 0.020 T (patch embed) | |
| **total** | 223 | **1.729** | | 16.4 T | 9.5 |

Attention memory: each 64-query tile of one head reads all of its crop's K and
V (n x 72 x 2 x 2 bytes), so K/V traffic from cache is sum(ceil(n/64) x n) x
16 heads x 288 B x 27 = 67 GB per page (125 GB/s); compulsory DRAM traffic (Q,
K, V read once, output written once) is 3.6 GB. It is not bandwidth bound. One
crop of 5032 patches holds 74% of the attention FLOPs.

**Prefill, 12 blocks** (T = 3788 rows, 18 layers; GEMM FLOP = 2 x T x K x
N_out x 18; causal attention FLOP = 4096 x sum(L^2) x 18 over the 12
sequences):

| class | GPU s/page | share | FLOP/page | TFLOP/s |
|---|---|---|---|---|
| gate + up (run side by side) | 0.083 | 36.0% | 0.858 T | 10.3 |
| down | 0.042 | 18.0% | 0.429 T | 10.3 |
| q + k + v (side by side) | 0.036 | 15.6% | 0.357 T | 9.9 |
| attention | 0.033 | 14.1% | 0.165 T | 5.0 |
| o_proj | 0.028 | 12.1% | 0.286 T | 10.2 |
| RoPE + KV store, SwiGLU, RMSNorm, lm_head (one row per sequence) | 0.010 | 4.5% | | |
| **total** | **0.232** | | 2.10 T | 9.0 |

**Decode, 12 blocks** (260 steps, 553 tokens; shares from the kernel level,
seconds = share x 0.703 s):

| class | share | GPU s/page |
|---|---|---|
| attention, partial (64-key chunks) | 23.8% | 0.167 |
| attention, merge | 6.8% | 0.048 |
| fused lm_head + argmax | 11.1% | 0.078 |
| GEMV down / up / gate / o / q / k / v | 9.7 / 8.3 / 7.9 / 7.4 / 4.8 / 3.5 / 3.5% | 0.317 |
| RMSNorm x 2 | 7.7% | 0.054 |
| RoPE + KV store, SwiGLU | 5.1% | 0.036 |
| embed, final norm, argmax partials | 0.6% | 0.004 |

Weights stream at 383 MB per step (99.6 GB per page): the GEMVs and head take
56% of 0.703 s, an effective 252 GB/s against the chip's nominal 400 GB/s.

**Outside the kernels** (`cb` level). Decode waits for every step before
encoding the next, so the GPU idles about 0.39 ms per step: 0.13 ms launch
latency, 0.13 ms encoding and about 0.13 ms of wait return, token readback and
row compaction. That is 12% of decode wall time at 12 blocks (0.100 s of wall
time beyond GPU busy time per page, against 0.004 s for vision and 0.007 s for
prefill). CPU readback is 0.7 ms per page, uploads 1.7 ms per page, and one
command buffer per vision layer costs 0.003 s per page.

### Server protocol (`src/serve.rs`, `src/bin/paddle-serve.rs`)

`paddle-serve [--model-dir DIR]` (default `default_model_dir()`) loads the
engine once and then answers batch requests from its parent on stdin/stdout
until stdin closes. Anything else on the command line prints the usage to
stderr and exits 2. The parent never links the engine (licence boundary): this
protocol is the whole contract. Version 1.

- **Frame.** 4 bytes unsigned big-endian `length`, then a UTF-8 JSON object of
  `length` bytes. A request frame is followed by a payload: the item images
  back to back in item order, each exactly its item's `len` bytes. Replies
  have no payload. Every frame written is flushed.
- **Limits** (constants in `serve`): header 1 MiB (length 0 or above is a
  framing error), 256 items per request, 64 MiB per item, 1 GiB payload per
  request. An item buffer is allocated only after its length passed the limits.
- **Hello** (first frame, once, after the model loaded):
  `{"type":"hello","protocol":1,"engine":"paddle","model":{"dir":"<canonical dir>","hash":"fnv1a64:<16 hex>"},"limits":{"max_items":256,"max_item_bytes":67108864,"max_request_bytes":1073741824},"options":["min_pixels"]}`.
  `options` lists the optional request options this server accepts besides
  `pixel_scale`; a client that wants one checks for it. If the model cannot be
  loaded the server writes `{"type":"error","id":null,"kind":"load","message":"..."}`
  instead and exits 1.
- **Model hash.** FNV-1a 64 (basis `0xcbf29ce484222325`, prime
  `0x100000001b3`) over every byte of `<dir>/config.json`, then the first
  `8 + N` bytes of `<dir>/model.safetensors` (N: the little-endian u64 in its
  first 8 bytes; N > 100 MiB is an error), written `fnv1a64:` + 16 lowercase
  hex digits. Computed from the files (the server uses the descriptors it
  loaded from), not the loaded structures, so the parent can compute the same
  value without loading the model.
- **Request.** `{"type":"read","id":17,"items":[{"id":0,"len":12345},{"id":1,"len":999}],"options":{"pixel_scale":0.6667}}`.
  `id`: u64 chosen by the parent. `items`: 1..=256 entries, each `id` a u64
  unique within the request and each `len` a u64 in 1..=64 MiB. `options` is
  optional (`null` is not accepted); the keys are `pixel_scale`, a number with
  0 < x <= 1, which becomes `ReadOptions::pixel_scale = Some(x)` (absent:
  `None`), and `min_pixels`, an integer with 1 <= x <= 112896, which becomes
  `ReadOptions::min_pixels = Some(x)` (absent: `None`, the model's own floor,
  112896, so a request can only lower it). A float for `min_pixels`, a string,
  `null`, zero, a value above its bound, or an unknown key is a bad request.
  Items are PNG or JPEG bytes (`CropImage::Encoded`, `max_tokens: None`).
- **Per-item image limits.** Checked from each item's header before its pixels
  are decoded or any buffer is sized from it (section 1.1): no side above
  40,000 px, at most 250,000,000 pixels, aspect ratio at most 200:1 (after a
  side under 28 px is stretched to 28, as the PaddleOCR-VL processor does). An
  item outside them, or one that does not decode, gets an `image` error with
  the reason in `detail`; the other items of the request are read as usual.
- **One library call per request.** The handler owns the request: the item
  bytes move into `CropImage::Encoded` without a copy. The server calls
  `Engine::read_crops_with_stats` once with all the items of the request and
  `ReadOptions { pixel_scale, min_pixels, ..ReadOptions::default() }`, never
  per item, so the engine plans its batches across the whole request.
- **Engine panic.** `serve::serve` catches a panic of the handler call. It
  still writes that request's reply, with every item
  `{"id":..,"error":"engine","detail":"engine panicked"}` and the top-level
  field `"exiting": true`, reads nothing more and exits with status 3: a
  panicked engine is not trusted with another request. Replies without a panic
  carry no `exiting` field.
- **Reply.** `{"type":"result","id":17,"seconds":1.234,"items":[...]}`: one
  entry per request item, in request order, each with the request's item `id`
  and exactly one of `"text"` or `"error"` with `"detail"`: `image` (the
  decoder's message or the limit refused), `truncated` (`ReadError::Truncated`:
  no detail, and the partial text is not sent), `engine` (the engine's
  message, or `engine panicked`). `seconds` is the wall time of the library
  call. `"exiting": true` only after a panic.
- **Error reply.** `{"type":"error","id":17,"kind":"...","message":"..."}`,
  `id` null when unknown. `framing` (length 0 or above the limit; header not
  UTF-8, not JSON or not an object; `items` missing or not a list of `{id,len}`
  with u64 values; end of input inside a frame) and `too-large` (more than 256
  items, an item above 64 MiB, payload above 1 GiB; the payload is not read)
  mean the stream is out of step: the server replies and exits 2.
  `bad-request` (well framed; the payload is read and discarded; `type` not
  `"read"`, `id` missing or not a u64, no items, duplicate item ids, an item
  `len` of 0, bad or unknown `options`) is answered and the server continues
  with the next frame.
- **Exit status.** 0: end of input exactly at a frame boundary. 1: model load
  failed (or stdout can no longer be written, the parent being gone). 2:
  command line, `framing` or `too-large`. 3: the engine panicked (after the
  `exiting` reply). Malformed input never panics.
- **A closed stdin ends the server.** Stdin is read on a thread of its own from
  the start (`serve::watch_input`); once it ends, a server still loading its
  model or inside a request ends itself `serve::ORPHAN_GRACE` (2 s) later, with
  status 0 and the stderr line `stdin closed while busy: ending`. So a server
  never outlives its client (killed, crashed) by more than that; a client
  closes stdin only once it wants no more replies.
- **stderr.** `paddle-serve: model loaded in 0.12 s`; per request, a line of
  phase timings (`paddle-serve: timings: 48 crops, 1 batches, 31584 patches,
  190 steps, 1270 tokens, 0 regrows; preprocess 0.016, vision 2.970 (wait
  2.985), prefill 0.468, decode 0.716, wall 4.240 s`: counts and seconds of
  `ReadStats`) and then the request's line (`paddle-serve: request 17: 48
  items, 47 ok, 1 failed, 9.81 s`, with `, engine panicked, exiting` appended
  after a panic) and one per error (`paddle-serve: error framing`). A panic
  hook prints only `paddle-serve: internal error at FILE:LINE`, never the
  payload. `scand` keeps only the numbers of the two per-request formats and
  matches them exactly (`src/reader/engine/timings.rs`), so a change of their
  words must be made there too.
- **Privacy.** No files are created; images exist only in memory, in the frames
  and the engine. Neither recognised text nor image bytes ever reach stderr or
  the logs.

Tests: `tests/serve_protocol.rs` runs the loop with an in-memory reader and
writer and a fake handler (framing, limits, bad requests followed by a valid
one, typed options, id mapping, one handler call per request with the item
bytes moved in, a panicking handler: reply with `exiting`, nothing more read,
status 3, model hash, the watched input). `tests/serve_gpu.rs` spawns the
binary with only `HOME`, `TMPDIR` and `USER` in its environment (`env_clear`;
Metal needs nothing more), sends two batches, the first with an item declaring
50000 x 50000 and a 214:1 strip that must fail alone as `image` errors, and
checks each text against the in-process library call for the same crops and
options. It fails without the model unless `ENGINE_SKIP_GPU_TESTS=1`, which
prints `SKIPPED:` and passes; `tests/parity.rs` does the same for missing
dumps.

### How scand uses the server (`src/reader/engine.rs`)

`engine:paddle` is a block reader: the pipeline cuts one lossless PNG per
layout block from the page image at full resolution (`src/pipeline/crop.rs`),
with the text of neighbouring blocks painted over in the paper colour, and the
reader sends those crops, up to 48 to a request (256 with the opt-in
`paddle_request_items`). It sends no text of Vision's: the engine reads pixels
only. Per request it sends `pixel_scale` = `paddle_max_dpi` (default 200) / the
scan's dpi when that is below 1 (never 1, which would still change the sizing),
and `min_pixels` only when `paddle_min_pixels` is below the model's own floor
(opt-in, at least 56,448). `paddle_strip_lines` (opt-in, 3 to 6; needs
`paddle_min_pixels` of at most 56,448) cuts each block into strips of a few
lines, one item each. A reader that needs a floor below the model's own
refuses a server whose hello does not list `min_pixels` (`EngineTooOld`).

Failures, per item: `image` and `engine` replies become `ReadError::Engine`
(the engine's message, shown only when document text may be shown); a
`truncated` reply becomes `ReadError::Truncated` ("the reply was cut off before
the model finished"). The server never sends the partial text, and the item
fails alone: its reading is not used, and the other items of the request keep
theirs. An empty item or one over 64 MiB is refused by `scand` itself as
`ReadError::Image`.

What the parent holds the server to:

- It starts the canonical path of the program (a regular executable owned by
  the user or root, not writable by group or others, in a directory with the
  same properties) in a new process group with only `HOME`, `TMPDIR` and `USER`
  in its environment. A frame that repeats a key in one JSON object is a
  protocol failure.
- The hello must be for protocol 1, engine `paddle`, the model hash `scand`
  computed for the same files, and all three `limits` as positive integers,
  with `max_items` at least the reader's batch size; the parent then never
  sends more items, bigger items or bigger requests than the smaller of the
  server's limits and its own (an item over the item limit fails alone, as an
  image error).
- A reply item must have exactly one of `text` and `error` as a string
  (`detail` a string if present, `exiting` a boolean if present). The parent
  holds at most one frame from the server that it has not asked for: a frame
  that arrives before the request is completely written, or a frame no request
  asked for, is a protocol failure.
- One deadline (the reader's timeout plus 5 s per item) covers both writing the
  request (non-blocking) and reading the reply. On any failure (deadline,
  protocol failure, a reply with `"exiting": true`, a server that exits) the
  parent kills the process group and reaps the leader (never signalling the
  group after the leader is reaped); the next request starts a new server, at
  most once per document. All servers are killed and reaped when `scand` ends.
  Requests of all engine readers in a process run one at a time, because a
  loaded GPU makes each engine several times slower.
- The servers are children of the job worker (`scand worker`), which exits
  `idle_unload_seconds` (default 60) after the last job, so the model is in
  memory only while a job runs. Dropping the reader, or the program's
  shutdown, kills its server, and a server whose client goes away ends itself
  (stdin watcher above).

## 7. What the engine does not do

The use is fixed (one prompt, greedy, crops in a batch), so these are left out:

- Chat template and tokenizer encoding: the prompt is two constant id arrays
  plus the image-token run. Only a decode-only tokenizer exists.
- Sampling: no temperature, top-k/p, repetition penalty, logit processors, or
  stop strings. Greedy argmax and EOS (id 2) only.
- Logits beyond what argmax needs: prefill computes `lm_head` only on each
  sequence's last row. Only token ids come back to the CPU; logits stay on
  the GPU (except in the parity test).
- Video and multi-image prompts, temporal grid t > 1, image-token placement
  anywhere but after the 5-token prefix.
- Streaming output, chunked prefill, prompt caching across requests,
  shared-prefix KV reuse (only 5 tokens precede the image), speculative
  decoding, beam search.
- Dynamic shapes beyond the model's: hidden sizes, heads, group size and bit
  width are compile-time constants; the config is checked against them and the
  engine refuses anything else.
- Generic dtype paths: bf16 activations, f32 accumulation and MLX 8-bit affine
  weights (plus the dense bf16 fc2) only.
- Padding and size buckets: crops are packed back to back with per-crop
  attention ranges, so no padded tokens are computed.
- HTTP API, model download, and model-format conversion. The one interface is
  the stdin/stdout server, `paddle-serve`.

Kept from the generic design: the real `smart_resize` with `min_pixels` and
`max_pixels`, Pillow-exact resampling, and mlx-vlm's exact rounding points,
because output must stay token-identical to the reference.

## 8. Reference behaviour the engine follows

- mlx-vlm 0.8.3's `paddleocr_vl` processor applies `smart_resize` with
  `min_pixels` 112896 and `max_pixels` 1003520 from `preprocessor_config.json`,
  so a whole page becomes 868 x 1120 (4960 patches); the engine reproduces its
  pixel values exactly. `max_new_tokens` is 512.
- The prompt template puts the image first and the task (`OCR:`) after it, so
  the shareable prefix is only 5 tokens.
- mlx-vlm 0.8.3 `batch_generate` does not work for this model (its processor
  stacks same-size images as temporal frames of one image, grid t = N, and
  generation fails with an IndexError), so the reference dumps are made one
  crop at a time with `generate`.
- mlx-vlm's position-embedding interpolation is not PyTorch's: when upsampling
  the 27x27 table it extrapolates the first row and column (no clamp at 0).
  The Hugging Face model uses PyTorch `F.interpolate` (align_corners=False,
  clamped), and the engine implements that; `ref/dump_reference.py` patches
  mlx-vlm the same way (`--torch-interp`, on by default), and the parity test
  asserts the dumps were made so. On every input tested (the 8 committed
  crops and 12 letter blocks) greedy tokens are identical either way.
- Pillow 13 changed the pass order of separable resampling (vertical first
  when the image shrinks vertically more than twice as much). The engine
  follows Pillow 13 and is bit-exact with it on all PNG inputs tested.

## 9. Why 8-bit weights

- Vision (compute-bound): the q8 GEMM reaches the same throughput as the dense
  bf16 fc2 GEMM (9.5-10.5 vs 10.3 TFLOP/s), so dequantising inside the tile
  load costs nothing visible. f16 weights would not speed it.
- Decode (bandwidth floor): 383 MB per step at int8 against about 730 MB at
  bf16/f16; the floor would roughly double (1 ms to 1.9 ms per step).
- The model is published with these 8-bit weights, so int8 is also the
  accuracy reference, and the engine maps the file in place without a
  converted copy.

## 10. Build, test, reproduce

`engine/paddle` is a standalone crate (its own `[workspace]`, not a member of
the root crate); `./install.sh` builds `paddle-serve` from it. Lints:
`clippy::all` and `unsafe_op_in_unsafe_fn` are denied in `Cargo.toml`;
`rustfmt.toml` sets the width. Anything that touches Metal or MLX must run
outside a sandbox. Below, `E=engine/paddle` in the repository, `R` its root,
and `S` any scratch directory outside the repository.

```sh
# Build, lint
cd $R/engine/paddle
cargo build --release
cargo clippy --release --all-targets
cargo fmt --check

# GPU-free tests (unit tests, tests/serve_protocol.rs)
cargo test --release --lib --test serve_protocol

# Reference environment (Python is debt; only for reference dumps and baselines).
# dump_reference.py loads the model from LM Studio's copy of the same pinned
# files, ~/.lmstudio/models/mlx-community/PaddleOCR-VL-1.8-8bit
uv venv -p 3.12 $S/venv
uv pip install --python $S/venv mlx==0.32.5 mlx-vlm==0.8.3 pillow==13.0.0

# Reference dumps of the committed crops (ref/render_inputs.sh renders them
# again; the fixtures are under $R/tests/fixtures) and of the letter blocks
$S/venv/bin/python ref/dump_reference.py --out $S/refdump \
    ref/inputs/*.png $R/tests/fixtures/vision/*.png
$S/venv/bin/python ref/dump_reference.py --out $S/jpegdump \
    $R/tests/fixtures/vision/upright.jpg $R/tests/fixtures/vision/rotated.jpg
sh ref/render_letter.sh target/release/bench $R/tests/fixtures/layout/letter.txt $S/letter
$S/venv/bin/python ref/dump_reference.py --out $S/letterdump $S/letter/block*.png

# GPU tests: parity and the server end to end. They fail without the model or
# the dumps; ENGINE_SKIP_GPU_TESTS=1 makes them print SKIPPED and pass instead.
# PADDLE_MODEL_DIR names the model folder, PADDLE_REF_DIR the dumps (default
# $TMPDIR/engine-paddle/refdump).
for d in refdump letterdump jpegdump; do
  PADDLE_REF_DIR=$S/$d cargo test --release -- --test-threads 1 --nocapture
done
```

Tools:

```sh
# Read crops (text to stdout, timings to stderr); FILE@N gives a length hint
./target/release/paddle-read $S/letter/block00.png@40 $S/letter/block08.png
# Score against ground-truth .txt files; --scale and --min-pixels try resize
# bounds. ref/render_accuracy.sh renders a synthetic ground-truth set.
sh ref/render_accuracy.sh $S/acc
./target/release/paddle-read --truth --quiet --reps 3 --scale 0.6667 $S/acc/full/*.png $S/acc/full/*.jpg

# Timings: per-phase times, GEMM/GEMV micro-benchmarks (the GEMV variants are
# checked bit-identical to the one-output-per-simdgroup kernel)
./target/release/bench refs $S/letterdump --reps 5 [--pages 4] [--serial] [--unfused]
./target/release/bench qmv 32
./target/release/bench gemm 4096
# Interleaved rounds of engine and mlx-vlm runs (numbers only; other GPU work
# hits all of them alike; summarise by the minimum per label)
zsh ref/bench_rounds.sh $S 5 > $S/rounds.log
# Profile reports (section 6): idle about 150 s before each run
for v in 0 cb 1; do PADDLE_PROFILE=$v ./target/release/bench refs $S/letterdump --reps 5; done
# Metal System Trace (Instruments) of one 12-block run
xcrun xctrace record --template 'Metal System Trace' --output $S/paddle.trace \
  --launch -- ./target/release/bench refs $S/letterdump --reps 1
```

`ref/bench_mlx.py` is the mlx-vlm baseline (`phases`, `generate`, `batch` and
`lmstudio` modes). Every timing figure is a minimum over repeated runs: the
GPU is shared with other work, which makes single runs unreliable.
