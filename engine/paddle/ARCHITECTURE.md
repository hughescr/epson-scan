# PaddleOCR-VL 1.8 engine (Rust + Metal)

A from-scratch inference engine for one job: greedy OCR of many block crops
of scanned pages with the fixed prompt `OCR:`, the whole batch at once, on an
Apple M3 Max shared with other GPU work. Licence GPL-3.0-or-later
(`LICENSE`): the Metal compute wrapper in `src/sys.rs` and the argmax kernels
in `src/text.metal` are adapted from erisinky
(https://github.com/Eriskii/erisinky, GPL-3.0-or-later), and several other
techniques follow it. `scand` runs the engine as a separate process over a
pipe (`paddle-serve`) and links none of its code. Other credits are in the
repository's `NOTICE`.

Model: `mlx-community/PaddleOCR-VL-1.8-8bit` at the revision pinned in the
repository's `models.json`, by default from scand's model folder
(`~/Library/Application Support/scand/models/paddle`, which `./install.sh`
provisions; `PADDLE_MODEL_DIR` or `--model-dir` names another), read-only,
mapped in place. The pinned files are opened once and everything is read
and mapped from those descriptors; in scand's model folder each descriptor
is first checked against what the install verified (scand's
`src/models/pin.rs`, compiled in as `pin` by `#[path]`; a changed file is
refused, naming `./install.sh`). 0.9 B parameters: a SigLIP-style vision tower (27 layers), a 2x2
patch-merging projector, and an ERNIE-4.5-0.3B-style decoder (18 layers).

## 1. Forward pass, exactly as implemented

All activations are bf16 between kernels; every kernel accumulates in f32.
Rounding points match MLX 0.32.5 / mlx-vlm 0.8.3 (section 3), because the
parity target is mlx-vlm's greedy output.

### 1.1 Preprocessing (CPU, `src/preprocess.rs`), bit-exact with mlx-vlm

1. Decode the crop to 8-bit RGB. PNG: the `png` crate (bit-exact with
   Pillow; 8/16-bit, grey, palette and alpha expanded the way Pillow's
   `convert("RGB")` does). JPEG: `zune-jpeg` 0.5 (pure Rust, NEON; no C
   library to build or link). It is not bit-identical to Pillow's
   libjpeg-turbo: on the two JPEG fixtures 0.23% and 0.18% of RGB samples
   differ, by 1 at most, and 0.23% / 0.18% of the bf16 model inputs differ;
   greedy tokens are identical on both. Binary PPM is accepted for tests.
   Before any pixel buffer is allocated, the size the header declares (PNG
   IHDR, JPEG SOF, PPM header; the width and height of an RGB8 crop) must
   pass `check_source_dims`: no zero side, no side above 40,000 px, at most
   250,000,000 pixels, all products checked. Otherwise the crop fails alone
   as `ReadError::Image` (`image is WxH px: a side above 40000 px` /
   `... more than 250000000 pixels`). zune-jpeg's own 16,384 px side limit
   is lifted to the format's 65,535 so that this check alone decides.
2. `smart_resize(h, w)` with factor 28 (patch 14 x merge 2):
   `h' = round(h/28)*28`, `w'` likewise (Python round, half to even); if
   `h'*w' > max_pixels = 1003520` (= 1280*28*28) scale down by
   `beta = sqrt(h*w/max_pixels)` with floor, at least one 28 px cell per
   side (the Python original gives 0 for an extreme aspect ratio); then, in
   a separate step, if `< min_pixels = 112896` (= 144*28*28, from
   `preprocessor_config.json`) scale up with ceil. The second step also
   runs after the cap, so a lowered `max_pixels` (`--scale`, `--max-pixels`)
   never takes a crop below `min_pixels`; if `min_pixels > max_pixels`,
   `min_pixels` wins. Without overrides the results are unchanged for every
   input that gave a size with no zero side (a unit test sweeps sizes up to
   40000 against the previous rule). `target_size` (used by
   planning and `preprocess`) rejects with an error, never a panic, a source
   outside the limits of step 1, an aspect ratio the processor rejects, a
   target side above 65536 or area above 2^26 pixels, and a pixel buffer
   whose length is not `3*w*h`; the crop then fails alone as
   `ReadError::Image`. Aspect rule, as the processor has it
   (`smart_resize` in the model's `image_processing_paddleocr_vl.py`; mlx-vlm
   0.8.3 `models/paddleocr_vl/processing_paddleocr_vl.py` is the same): after
   a side under 28 px is stretched to 28, `max(h, w) / min(h, w) > 200` is
   refused (`aspect ratio above 200:1`). Within 200:1 and with
   `max_pixels >= 200*28^2 = 156800` the cap never needs the one-cell floor,
   so the target never exceeds `max_pixels`; a `pixel_scale` cap may be
   raised back towards `min_pixels`; each side is rounded up to a cell, so
   the target can exceed `min_pixels` by about 28 px times the sum of its
   sides, which with `min_pixels <= 112896` stays far below 1003520.
   Unit tests sweep sizes around 200:1 against a port of the processor and
   check every accepted target against `max_pixels`.
3. Resize with Pillow 13 BICUBIC on 8-bit RGB (`Image.resize`, reducing_gap
   none): separable passes with fixed-point coefficients (PRECISION_BITS 22,
   support 2 x scale), u8 clamp after each pass. Pass order follows Pillow 13:
   horizontal first unless `dy > 0 && dy > 2*dx` (pixels removed vertically
   more than twice the horizontal). This rule changes results; it is why
   `rotated.png` first mismatched.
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
   0; section 8 explains why not mlx-vlm's variant), added in place.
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

Activations per batch (bf16): vision 2 x T x 1152 (h, hn) + T x 3456 (qkv) +
T x 1152 (att) + T x 4304 (ff); decoder KV cache 18 layers x 2 x 256 values
per token slot (18 KB per token); the engine reserves `prompt + reserve`
slots per sequence, `reserve` from the caller's length hint (section 6).

## 3. Numerics that must match MLX for token-exact output

Checked one by one against MLX (scratch scripts, 0 mismatches unless noted):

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
greedy tokens match exactly (section 6).

## 4. Token counts

Patches = gh x gw after `smart_resize`; image tokens = patches / 4; prompt
= image tokens + 13.

| input (w x h) | resized (w x h) | patch grid | patches | image tokens | new tokens |
|---|---|---|---|---|---|
| `word.png` "Total:" 124 x 64 | 476 x 252 (min_pixels upscale) | 18 x 34 | 612 | 153 | 2 |
| `line.png` 1577 x 73 | 1568 x 84 | 6 x 112 | 672 | 168 | 21 |
| `small_print.png` 1651 x 51 | 1932 x 84 (upscaled) | 6 x 138 | 828 | 207 | 33 |
| `codes.png` 1950 x 65 | 1848 x 84 | 6 x 132 | 792 | 198 | 50 |
| `amounts.png` 275 x 209 | 392 x 308 (upscaled) | 22 x 28 | 616 | 154 | 39 |
| `paragraph.png` 1230 x 272 | 1232 x 280 | 20 x 88 | 1760 | 440 | 67 |
| test letter, typical block (2-4 lines) | | 8-20 x 42-150 | 500-1300 | 125-330 | 4-72 |
| test letter, largest block (body text) | 2072 x 476 | 34 x 148 | 5032 | 1258 | 125 |
| test letter, 12 blocks together | | | 14528 | 3632 | 404 |
| test letter, 36 line crops | | | 23728 | 5932 | |
| whole page 2545 x 3328 | 868 x 1120 (max_pixels cap) | 80 x 62 | 4960 | 1240 | 413 |

Prompt length = image tokens + 13.

`min_pixels` inflates small crops: a 124 x 64 word becomes 612 patches, about
15 times the 40 its native resolution would give. `max_pixels` caps a whole page at about 1003520
pixels, which is why the whole page (4960 patches) is cheaper than its own
blocks (14528): blocks are processed near native 300 dpi resolution, the page
is downscaled about 2.9x by area.

## 5. FLOPs per phase

Vision linear layers per patch per layer: qkv 7.96 M, out 2.65 M, fc1 9.92 M,
fc2 9.92 M = 30.45 M; x 27 = 822 MFLOP per patch (+1.35 M patch embedding).
Vision attention per crop: 4 x N^2 x 1152 per layer x 27 (N = crop patches).
Projector: 51.9 MFLOP per image token (13 MFLOP per patch).
Decoder: 2 x 255 M = 0.51 GFLOP per prompt token (lm_head only for the last
row), plus causal attention; decode 2 x 361 M = 0.72 GFLOP per new token,
streaming 383 MB of weights per step.

| phase | test letter, 12 blocks | whole page |
|---|---|---|
| vision linear | 11.9 TFLOP | 4.08 TFLOP |
| vision attention | 4.4 TFLOP (one 5032-patch block is 3.2 of it) | 3.06 TFLOP |
| projector | 0.19 TFLOP | 0.06 TFLOP |
| decoder prefill | 1.9 TFLOP (3788 tokens) | 0.64 TFLOP |
| decoder decode | 404 tokens: 0.29 TFLOP, 125 batched steps x 383 MB | 413 steps x 383 MB |

The vision tower is compute-bound and dominates; decode is bandwidth-bound
(about 1 ms per step at ~400 GB/s is the floor, whatever the batch size up
to a few dozen rows).

## 6. Rust engine (this crate)

Layout:

- `src/api.rs`: the public entry point `read_crops` (below).
- `src/sys.rs`: the only `unsafe` module: mmap (read-only, shared, 16 KiB
  pages), Metal device, two command queues, pipelines (objc2-metal), no-copy
  buffer over the mmap, shared buffers, command batches (serial or
  concurrent-dispatch encoders with explicit buffer barriers; commit now,
  wait later), the profiling hooks (`PADDLE_PROFILE`, section "Per-kernel
  profile").
- `src/profile.rs`: profiling records and reports (safe code; identical
  module in engine/ovis).
- `src/weights.rs`: safetensors header parse, tensor lookup, q8/bf16 linear
  descriptors (byte offsets into the one mapped buffer).
- `src/config.rs`: `config.json` + `preprocessor_config.json`, with the
  shapes the kernels hard-code checked.
- `src/preprocess.rs`: smart_resize, Pillow-exact bicubic, normalise, patches.
- `src/vision.rs` + `src/kernels.metal`: vision tower and projector for a
  packed batch of crops; one command buffer per layer.
- `src/text.rs` + `src/text.metal`: decoder: packed prefill of all prompts
  (per-sequence causal attention, no padding), batched greedy decode of all
  unfinished rows with per-row EOS stop and compaction, only token ids read
  back per step.
- `src/tokenizer.rs`: decode-only (byte fallback, special tokens skipped).
- `src/bin/paddle-read.rs`: command-line front end of `read_crops` (text and
  per-phase timings; `--truth` scores against `.txt` ground truth).
- `src/serve.rs`: the server protocol (frames, limits, request validation,
  reply builders, model hash, GPU-free request loop); `src/bin/paddle-serve.rs`:
  the long-lived server binary that wires the loop to a loaded `Engine`
  (section "Server protocol" below). Tests: `tests/serve_protocol.rs`
  (GPU-free), `tests/serve_gpu.rs` (spawns the binary).
- `src/bin/bench.rs`: per-phase timings against reference dumps, GEMM and
  GEMV micro-benchmarks; `tests/parity.rs`: parity and API tests.

Kernels: tiled GEMM (64x64x32, bf16 threadgroup tiles, simdgroup 8x8 MMA,
fused bias/GELU/residual epilogue; q8 weights dequantised in the tile load);
flash attention for the vision tower (64 queries x 1 head per threadgroup,
per-crop key range); causal prefill attention (GQA); split-key decode
attention (64-key chunks + merge pass); q8 GEMV for decode in two forms with
identical arithmetic: one row per threadgroup (`qmv`, used for 1-2 rows) and
4 outputs x 4 rows per simdgroup (`qmvb4_4`, used for 3+ rows, so each weight
load serves 4 rows); fused `lm_head` + argmax (`head_argmax*` writes one
best value and index per threadgroup, `argmax_partials` reduces them, so the
150k-wide logits never reach memory); RMSNorm/LayerNorm; RoPE kernels;
`copy16` for KV relocation.

### Public API (`src/api.rs`)

```rust
pub fn read_crops(crops: &[Crop], opts: &ReadOptions) -> Vec<Result<String, ReadError>>;
impl Engine { pub fn read_crops(&self, crops: &[Crop], opts: &ReadOptions) -> Vec<Result<String, ReadError>>; }
pub struct Crop { pub image: CropImage, pub max_tokens: Option<usize> }
pub enum CropImage { Encoded(Vec<u8>), Rgb8 { width, height, data } }
pub enum ReadError { Image(String), Truncated { text: String }, Engine(String) }
```

The free function loads the engine (about 0.1 s) and reads one job (if the
load fails, every crop gets `ReadError::Engine`);
`Engine::read_crops` reuses a loaded engine; `read_crops_with_stats` also
returns per-phase times. Results come back in input order, one per crop; a
crop whose bytes do not decode gets `ReadError::Image` and the rest are read.

- **Length hint and truncation rule.** `max_tokens` only sizes the crop's KV
  cache region (`min(h + h/4 + 8, 512)` slots after the prompt; 512 without a
  hint) and orders crops into batches. It never stops generation: a crop that
  reaches its region's end before end-of-sequence gets a larger region
  (`min(max(2r, r + 32), 512)`; the cache buffer grows by 25% or more if
  needed, old contents copied on the GPU), so its tokens are identical with
  any hint. Generation stops at end-of-sequence or at 512 new tokens (the
  model's limit). A crop that reaches 512 without end-of-sequence returns
  `ReadError::Truncated { text }` with the text read so far: never a silent
  cut.
- **Batches and memory budget.** `memory_budget` (default 8 GiB) bounds the
  mapped weights (1.0 GB) plus the buffers of the batches in flight (vision
  activations, prompt activations, KV cache). Crops are sorted by KV
  reservation, longest first, and packed into batches of at most
  `max_batch_crops` (default 64) within `(budget - weights - 64 MB) / 2`
  (two batches are alive while overlapping; `/ 1` without overlap). Vision
  activations dominate (about 29 KB per patch; a block crop of the test
  letter averages 1210 patches), then KV (18 KB per slot). At the defaults
  the budget binds before the crop limit: 16 letter pages (192 crops) run
  as 4 batches of about 48. Sorting puts crops of similar
  length together, so short batches finish early.
- **Overlap.** Batch k+1's vision runs on the second command queue while
  batch k decodes on the main queue; batch k+2 is decoded and preprocessed
  on CPU threads meanwhile. `overlap: false` runs the phases one after
  another.
- **Determinism.** Every kernel computes each crop's rows without reading
  other rows (attention ranges are per crop; GEMM, GEMV and norms are row
  independent with a fixed summation order), so a crop's tokens do not
  depend on its batch. Tested: each crop alone, the batch reversed, batches
  of 2 and 3 with and without overlap, hint 1 (forces regrowth), serial or
  concurrent encoder, fused or unfused `lm_head`: tokens identical in all.

### Parity (tests/parity.rs; every crop of a set in ONE batch)

Reference: `ref/dump_reference.py` (mlx-vlm 0.8.3 with PyTorch-style
position interpolation). Three input sets, dumps in scratch: the 8 committed
synthetic/fixture crops; the 12 synthetic letter blocks (`ref/render_letter.sh`:
generic prose in Times New Roman cut to the block geometry of
`tests/fixtures/layout/letter.txt`; the measurements below are of a 12-block
page of 14528 patches); and two JPEG fixtures (upright, rotated).

| stage | gate | 8 synthetic crops | 12 letter blocks | 2 JPEG |
|---|---|---|---|---|
| pixel values | PNG bit-exact; JPEG under 1% | 0 mismatches | 0 mismatches | 0.23%, 0.18% (section 1.1) |
| prompt ids, detokenised text | exact | equal | equal | equal |
| patch + position embedding | rel-RMS <= 0.001 | 0.00001-0.00003 | 0.00000-0.00008 | 0.0004 |
| vision layer 0 | rel-RMS <= 0.01 | 0.0022-0.0024 | 0.0022-0.0024 | 0.0024-0.0025 |
| vision output | rel-RMS <= 0.11, mean row cosine >= 0.99 | 0.011-0.064 | 0.026-0.094 | 0.053-0.072 |
| projector output | rel-RMS <= 0.15, mean row cosine >= 0.98 | 0.015-0.075, cos >= 0.996 | 0.034-0.142, cos >= 0.987 | 0.073-0.088, cos >= 0.995 |
| first-step logits | reported | rel-RMS 0.011-0.027, max abs 0.31 | 0.011-0.041, max abs 0.28 | 0.021-0.026, max abs 0.22 |
| greedy tokens | identical | 258/258, all 8 exact | 553/553, all 12 exact | 46/46, both exact |

The vision tolerance is set by MLX's own bf16 noise: on the same inputs,
mlx-vlm in bf16 differs from mlx-vlm in f32 by rel-RMS 0.011-0.077 at the
vision output and 0.015-0.100 at the projector (0.100 on letter block 9).
The engine differs from both by about the same amount in another direction,
so engine vs mlx-vlm bf16 can reach about sqrt(2) times that (0.142 on block
9); the gates are set there. Worst-row cosine is reported
but not gated: near-blank background patches amplify rounding through
LayerNorm (worst rows 0.71-0.99, in both the engine-vs-MLX and the MLX
bf16-vs-f32 comparison). The decoder matches more tightly because its GEMV
copies MLX's lane partition and summation order.

### Timings

Apple M3 Max shared with other GPU work. Each figure states whether the GPU
was quiet or loaded (another engine benchmarking at the same time; loaded
runs were 1.3 to 20 times slower than quiet ones, at random). Loaded figures
come from interleaved rounds (`ref/bench_rounds.sh`: every configuration once
per round, engine and mlx-vlm back to back) and are minimums over rounds;
compare them only with each other.

Synthetic letter blocks (12 crops with the block geometry of the test
letter, 553 new tokens, 260 decode steps; hints = reference token counts):

| run | GPU | vision + projector | prefill | decode | total |
|---|---|---|---|---|---|
| engine before this phase (commit c344358), 12 blocks | quiet, min of 5 | 1.70 | 0.231 | 0.721 | 2.80 |
| engine now, serial encoder, unfused head, 12 blocks | quiet, min of 5 | 1.71 | 0.232 | 0.697 | 2.77 |
| engine now, concurrent encoder, unfused head, 12 blocks | quiet, min of 5 | | | 0.676 | |
| engine before, 48 blocks (4 pages) in one batch | loaded, min of 5 rounds | 8.96 | 1.15 | 3.01 | 13.5 |
| engine now (defaults), 48 blocks in one batch | loaded, min of 5 rounds | 8.16 | 1.07 | 1.33 | 10.9 |
| engine now, serial unfused, 48 blocks | loaded, min of 5 rounds | 8.67 | 1.14 | 1.47 | 12.5 |

End to end through `paddle-read` (file decode + preprocess + vision +
prefill + decode, engine load excluded) against mlx-vlm `generate` (one crop
at a time, the way mlx-vlm runs this model; `batch_generate` fails, section
8), loaded GPU, seconds per job:

| job | engine, min | mlx-vlm, min | same-round ratios (mlx-vlm / engine) |
|---|---|---|---|
| 1 page, 12 blocks | 3.54 (5 rounds) | 5.60 (3 rounds) | 1.02, 1.60, 0.97 |
| 4 pages, 48 blocks (1 batch) | 12.6 (5 rounds) | 26.3 (3 rounds) | 3.04, 2.09, 4.21 |
| 16 pages, 192 blocks (4 batches of about 48) | 51.2 (3 rounds) | 295 (1 round) | 3.93 |

The 12-block ratios scatter because the engine's 260 short decode steps
are the part most exposed to the other process's bursts. On a quiet GPU the
engine took 2.8 s for the 12 blocks (table above); the quiet mlx-vlm figure
for these synthetic blocks is still to be taken (commands in section 10).

A 300 dpi test page (2545 x 3328, not kept in the repository), engine
at commit c344358 (before the decode GEMV, fused head and overlap work of
this phase), GPU quiet, minimum of 5 runs after one warm-up. Seconds per
page.

| system | preprocess | vision | projector | prefill | decode | total | new tokens |
|---|---|---|---|---|---|---|---|
| **engine, 12 blocks, one batch** | 0.036 (CPU) | 1.70 (vision + projector, GPU) | | 0.23 | 0.39 (125 steps) | **2.44** (wall) | 404 |
| engine, 4 pages (48 blocks) in one batch, per page | 0.037 | 1.75 | | 0.22 | 0.25 | 2.30 | 404 |
| mlx-vlm phases, 12 blocks sequential | 0.067 | 1.79 | 0.026 | 0.35 | 1.03 (2.56 ms/token) | 3.30 | 404 |
| mlx-vlm `generate`, 12 blocks sequential | | | | | | 3.07 | |
| LM Studio, 12 blocks sequential | | | | | | 3.43 | 416 |
| LM Studio, 12 blocks 4 concurrent | | | | | | 2.79 | |
| **engine, whole page as one crop** | 0.064 | 0.81 | | 0.10 | 0.97-1.07 (413 steps) | **2.08-2.19** | 413 |
| mlx-vlm phases, whole page | 0.055 | 0.72 | 0.006 | 0.11 | 1.06 (2.56 ms/token) | 1.96 | 413 |
| LM Studio, whole page | | | | | | 2.17 | 414 |
| engine, 36 line crops | 0.054 | 2.17 | | 0.35 | 0.22 (25 steps) | 2.86 | 381 |

Other figures:

- Engine load (mmap + Metal compile + tables): 0.05-0.19 s. mlx-vlm load:
  0.41 s. Engine peak memory footprint on the 12-block page: 773 MB (the
  weights are mapped from LM Studio's file, not copied); mlx-vlm peak MLX
  memory 2203 MB.
- mlx-vlm decode rate: 391 tok/s on blocks and 390 tok/s on the whole page
  (2.56 ms per token). The engine's batched decode costs about 3.1 ms per
  step with 1-12 rows; 404 tokens took 125 steps.
- Earlier baselines taken while other agents loaded the GPU were 30-80%
  slower (mlx-vlm 12 blocks 4.74 s, LM Studio 12 blocks 6.22 s); only the
  quiet re-measure above is used for comparisons.

Where the engine's time goes: section "Per-kernel profile" below.

Reading (test page, engine at c344358): on blocks the engine is 1.35x
faster than mlx-vlm phases (3.30 s), 1.26x faster than mlx-vlm `generate`
(3.07 s), 1.4x faster than
LM Studio sequential (3.43 s) and 1.14x faster than LM Studio with 4
concurrent requests (2.79 s). The gain comes from batched decode (1.03 to
0.39 s) and packed prefill (0.35 to 0.23 s); the vision tower runs at MLX
speed (1.70 vs 1.82 s). On the whole page, a single sequence, the engine is
not faster: 2.08-2.19 s against mlx-vlm 1.96 s and LM Studio 2.17 s,
because its vision attention is 10% slower on one 4960-patch crop and its
single-row decode step costs the same as MLX's.

### Per-kernel profile

**Method.** Apple GPUs sample counters only at stage (pass) boundaries:
on this M3 Max `supportsCounterSampling` is true for
`MTLCounterSamplingPointAtStageBoundary` and false for the dispatch, draw,
tile and blit points, and the only counter set is `timestamp`. Per-dispatch
timestamps inside one compute pass are therefore not available through the
Metal 3 API (Metal 4's `MTL4ComputeCommandEncoder.writeTimestamp` would need
the MTL4 command model). `src/profile.rs` and the hooks in `src/sys.rs` give
two levels, selected by an environment variable read when the engine loads:

- `PADDLE_PROFILE=cb`: the command-buffer timeline only (creation, commit,
  `GPUStartTime`/`GPUEndTime`, CPU blocked in waits, readback and upload
  time). Encoding is unchanged.
- `PADDLE_PROFILE=1` (any value other than `cb`, `0`, `off`): also every
  dispatch. Each dispatch gets its own compute pass in the same command
  buffer, with start and end timestamps written to an
  `MTLCounterSampleBuffer` and resolved after the wait. The resolved values
  are nanoseconds of mach uptime, the clock of `GPUStartTime` (checked: the
  first pass of a buffer starts within 1 us of `GPUStartTime`); the 24 MHz
  `queryTimestampFrequency` does not apply to them.
- Unset, `0` or `off`: nothing is recorded; each hook is one branch on an
  `Option`. `PADDLE_PROFILE_TRACE=FILE` writes the timeline as CSV.

Every dispatch carries a tag `phase.class` (`b.tag(...)` in `vision.rs` and
`text.rs`). Metal orders passes only where they share a written buffer, so
independent passes (q/k/v, gate/up) can overlap; the "GPU s" columns below
split overlapping time evenly between the passes active at each instant,
so the classes of a phase add up to the union of its spans.

**Distortion** (12 letter blocks, min of 5 runs after a warm-up, each
configuration after 150 s idle):

| phase | GPU s, profiling off | `cb` | kernel level (buffers) | kernel level, union of dispatch spans |
|---|---|---|---|---|
| vision + projector | 1.728 | 1.713 | 1.722 | 1.721 |
| prefill | 0.231 | 0.231 | 0.231 | 0.231 |
| decode | 0.703 | 0.699 | 1.124 | 0.759 |

Vision and prefill: no measurable distortion. Decode: the 61,880 extra
passes per page add about 6 us each between dispatches (0.38 s per page)
and serialise the concurrent encoder; the union of spans is 8% above the
unprofiled GPU time and small kernels are overstated, so decode rows give
shares, and seconds are the share times the unprofiled 0.703 s. Tokens are
identical at every level (digest `4a36e90c002e174c` for 12 blocks,
`4cae7ee07da391b9` at `--scale 0.6667`, `1a16a9f3339d69a5` for 48).

**Thermal.** The GPU slows under sustained compute load: the 12-block job
back to back after 3 minutes idle gives vision 1.71-1.73 s for the first
10 runs (60 s), then 1.79-1.89 s (+5-10%); decode, which is bandwidth
bound, stays at 0.68-0.74 s. Runs taken without idle gaps were up to 50%
slower. Every figure here comes from runs after an idle gap; the 48-block
job still drifts inside one run (vision 6.87 to 7.55 s).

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

Attention memory: each 64-query tile of one head reads all of its crop's
K and V (n x 72 x 2 x 2 bytes), so K/V traffic from cache is
sum(ceil(n/64) x n) x 16 heads x 288 B x 27 = 67 GB per page (125 GB/s);
compulsory DRAM traffic (Q, K, V read once, output written once) is
3.6 GB. It is not bandwidth bound; at 7.9 TFLOP/s it runs 27% below the
engine's own GEMMs and below engine/ovis's ViT attention (10.8 TFLOP/s at
head dim 64). One crop of 5032 patches holds 74% of the attention FLOPs.

At `--scale 0.6667` (9160 patches, sum of n^2 = 9.13 M): attention 0.150 s
(16.6%, 7.6 TFLOP/s), fc1 0.240 (26.5%, 10.2), fc2 0.223 (24.6%, 11.0),
qkv 0.193 (21.3%, 10.2), out_proj 0.064 (7.0%, 10.3), rest 0.035; total
0.905 s. 48 blocks: per page within 0.5% of the 12-block figures (vision
1.720 s per page).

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

`--scale 0.6667`: 0.144 s (GEMMs 9.9 TFLOP/s). 48 blocks: 0.225 s per page.

**Decode, 12 blocks** (260 steps, 553 tokens; shares from the kernel level,
seconds = share x 0.703 s):

| class | share | GPU s/page | note |
|---|---|---|---|
| attention, partial (64-key chunks) | 23.8% | 0.167 | |
| attention, merge | 6.8% | 0.048 | |
| fused lm_head + argmax | 11.1% | 0.078 | |
| GEMV down / up / gate / o / q / k / v | 9.7 / 8.3 / 7.9 / 7.4 / 4.8 / 3.5 / 3.5% | 0.317 | |
| RMSNorm x 2 | 7.7% | 0.054 | |
| RoPE + KV store, SwiGLU | 5.1% | 0.036 | |
| embed, final norm, argmax partials | 0.6% | 0.004 | |

Weights stream at 383 MB per step (99.6 GB per page): the GEMVs and head
take 56% of 0.703 s, an effective 252 GB/s against the chip's nominal
400 GB/s. 48 blocks (65 steps per page, 3-4 rows per GEMV): attention
partial 27.5%, merge 4.3%, down 11.9%, lm_head 10.9%, o 10.2%, up 9.3%,
gate 7.7%, q/k/v 9.7%, RMSNorm 4.9%.

**Outside the kernels** (`cb` level, seconds per page):

| phase | command buffers | blocking waits | wall - GPU busy | of which commit to GPU start | CPU encode |
|---|---|---|---|---|---|
| vision, 12 blocks | 30 | 30 (all at the end) | 0.004 | 0.003 | 0.001 |
| prefill | 1 | 1 | 0.007 | 0.006 | 0.000 |
| decode, 12 blocks | 260 | 260 | 0.100 | 0.033 | 0.033 |
| decode, 48 blocks | 65 | 65 | 0.027 | 0.010 | 0.008 |

Decode waits for every step before encoding the next, so the GPU idles
0.39 ms per step: 0.13 ms launch latency, 0.13 ms encoding and about
0.13 ms of wait return, token readback and row compaction. That is 12% of
decode wall time at 12 blocks. CPU readback is 0.7 ms per page, uploads
1.7 ms per page. One command buffer per vision layer costs 0.003 s per page.

**Targets, ranked by seconds per page at stake (12 blocks unless stated):**

Output unchanged (engineering only):

1. Decode CPU round trip, 0.100 s (0.027 s at 48 blocks): keep two step
   buffers in flight as engine/ovis does (stop noticed one step late, extra
   step discarded). Expected saving 0.07-0.09 s: the encode and readback
   overlap the GPU; part of the launch latency remains.
2. Vision GEMMs, 1.13 s at 10.2-11.0 TFLOP/s: an independent report gives
   12-13.3 TFLOP/s for a 4096^3 half-precision GEMM on this chip. At
   12.5 TFLOP/s the saving is about 0.18 s (prefill GEMMs add 0.03 s).
   Output stays identical if each output keeps the same K order (32-wide k
   tiles, ascending). The q8 dequantisation in the tile load is not the
   limit: q8 GEMMs run at 10.2-10.4 TFLOP/s against 11.0 for the bf16 fc2,
   so at most 0.06 s is at stake there.
3. Decode GEMVs and head, 0.395 s at about 250 GB/s: 350 GB/s would save
   about 0.11 s; keep each output's summation order.

Changes numerics (token parity must be re-checked):

4. Vision attention, 0.540 s at 7.9 TFLOP/s (0.150 s at `--scale
   0.6667`): engine/ovis's ViT attention reaches 10.8 TFLOP/s; at that rate
   the saving is 0.14 s (0.04 s scaled). Head dim 72 and one head per
   threadgroup are the suspects; a different key-block size changes the
   online-softmax order.
5. Decode attention, 0.215 s (31% of decode): the partial kernel takes
   about 39 us per layer-step in the kernel-level profile for a few
   hundred keys per row; larger chunks change the merge order. Saving
   uncertain, at most about 0.1 s.

Not worth doing (measured): LayerNorm/RMSNorm in vision and prefill
(0.016 s), RoPE (0.017 s), position embedding (0.0005 s), the projector
merge (0.0002 s), per-layer vision command buffers (0.003 s), readback
(0.0007 s).

### Server protocol (`src/serve.rs`, `src/bin/paddle-serve.rs`)

`paddle-serve [--model-dir DIR]` (default `default_model_dir()`) loads the
engine once and then answers batch requests from its parent on stdin/stdout
until stdin closes. Anything else on the command line prints the usage to
stderr and exits 2. The parent never links the engine (licence boundary):
this protocol is the whole contract. Version 1.

- **Frame.** 4 bytes unsigned big-endian `length`, then a UTF-8 JSON object
  of `length` bytes. A request frame is followed by a payload: the item
  images back to back in item order, each exactly its item's `len` bytes.
  Replies have no payload. Every frame written is flushed.
- **Limits** (constants in `serve`): header 1 MiB (length 0 or above is a
  framing error), 256 items per request, 64 MiB per item, 1 GiB payload per
  request. An item buffer is allocated only after its length passed the limits.
- **Hello** (first frame, once, after the model loaded):
  `{"type":"hello","protocol":1,"engine":"paddle","model":{"dir":"<canonical dir>","hash":"fnv1a64:<16 hex>"},"limits":{"max_items":256,"max_item_bytes":67108864,"max_request_bytes":1073741824},"options":["min_pixels"]}`.
  `options` lists the optional request options this server accepts besides
  `pixel_scale`; a server from before `min_pixels` has no such key, and a client
  that wants the option refuses to start with one. If the model cannot be loaded the server writes
  `{"type":"error","id":null,"kind":"load","message":"..."}` instead and exits 1.
- **Model hash.** FNV-1a 64 (basis `0xcbf29ce484222325`, prime
  `0x100000001b3`) over every byte of `<dir>/config.json`, then the first
  `8 + N` bytes of `<dir>/model.safetensors` (N: the little-endian u64 in its
  first 8 bytes; N > 100 MiB is an error), written `fnv1a64:` + 16 lowercase
  hex digits. Computed from the files, not the loaded structures, so the
  parent can compute the same value without loading the model.
- **Request.** `{"type":"read","id":17,"items":[{"id":0,"len":12345},{"id":1,"len":999}],"options":{"pixel_scale":0.6667}}`.
  `id`: u64 chosen by the parent. `items`: 1..=256 entries, each `id` a u64
  unique within the request and each `len` a u64 in 1..=64 MiB. `options` is
  optional (`null` is not accepted); the keys are `pixel_scale`, a number
  with 0 < x <= 1, which becomes `ReadOptions::pixel_scale = Some(x)` (absent:
  `None`), and `min_pixels`, an integer with 1 <= x <= 112896, which becomes
  `ReadOptions::min_pixels = Some(x)` (absent: `None`, the model's own floor,
  112896, so a request can only lower it); a float, a string, `null`, zero or a value above 112896 is a bad
  request, and so is an unknown key. A request without `min_pixels` is
  byte for byte what protocol 1 always was, so the version is unchanged; a
  server from before the key existed answers a request that has it with
  `bad-request`. Items are PNG or JPEG bytes (`CropImage::Encoded`,
  `max_tokens: None`).
- **Per-item image limits.** Checked from each item's header before its
  pixels are decoded or any buffer is sized from it (section 1.1): no side
  above 40,000 px, at most 250,000,000 pixels, aspect ratio at most 200:1
  (after a side under 28 px is stretched to 28, as the PaddleOCR-VL
  processor does). An item outside them, or one that does not decode, gets
  an `image` error with the reason in `detail`; the other items of the
  request are read as usual.
- **One library call per request.** The handler owns the request: the item
  bytes move into `CropImage::Encoded` without a copy. The server calls
  `Engine::read_crops` once with all the items of the request and
  `ReadOptions { pixel_scale, min_pixels, ..ReadOptions::default() }`, never per item, so
  the engine batches the whole request.
- **Engine panic.** `serve::serve` catches a panic of the handler call. It
  still writes that request's reply, with every item
  `{"id":..,"error":"engine","detail":"engine panicked"}` and the top-level
  field `"exiting": true`, reads nothing more and exits with status 3: a
  panicked engine is not trusted with another request. Replies without a
  panic carry no `exiting` field.
- **Reply.** `{"type":"result","id":17,"seconds":1.234,"items":[...]}`: one
  entry per request item, in request order, each with the request's item `id`
  and exactly one of `"text"` or `"error"` with `"detail"`: `image` (the
  decoder's message or the limit refused), `truncated`
  (`ReadError::Truncated`: no detail, and the partial text is not sent),
  `engine` (the engine's message, or `engine panicked`). `seconds` is the
  wall time of the library call. `"exiting": true` only after a panic.
- **Error reply.** `{"type":"error","id":17,"kind":"...","message":"..."}`,
  `id` null when unknown. `framing` (length 0 or above the limit; header not
  UTF-8, not JSON or not an object; `items` missing or not a list of
  `{id,len}` with u64 values; end of input inside a frame) and `too-large`
  (more than 256 items, an item above 64 MiB, payload above 1 GiB; the
  payload is not read) mean the stream is out of step: the server replies and
  exits 2. `bad-request` (well framed; the payload is read and discarded;
  `type` not `"read"`, `id` missing or not a u64, no items, duplicate item
  ids, an item `len` of 0, bad or unknown `options`) is answered and the
  server continues with the next frame.
- **Exit status.** 0: end of input exactly at a frame boundary. 1: model load
  failed (or stdout can no longer be written, the parent being gone). 2:
  command line, `framing` or `too-large`. 3: the engine panicked (after the
  `exiting` reply). Malformed input never panics.
- **A closed stdin ends the server.** Stdin is read on a thread of its own
  from the start (`serve::watch_input`); once it ends, a server still
  loading its model or inside a request ends itself `serve::ORPHAN_GRACE`
  (2 s) later, with status 0 and the stderr line `stdin closed while busy:
  ending`. So a server never outlives its client (killed, crashed) by more
  than that; a client closes stdin only once it wants no more replies.
- **stderr.** `paddle-serve: model loaded in 0.12 s`; per request, a line of
  phase timings (`paddle-serve: timings: 48 crops, 1 batches, 31584 patches,
  190 steps, 1270 tokens, 0 regrows; preprocess 0.016, vision 2.970 (wait
  2.985), prefill 0.468, decode 0.716, wall 4.240 s`: counts and seconds of
  `ReadStats`) and then the request's line
  (`paddle-serve: request 17: 48 items, 47 ok, 1 failed, 9.81 s`, with
  `, engine panicked, exiting` appended after a panic) and one per error
  (`paddle-serve: error framing`). A panic hook prints only
  `paddle-serve: internal error at FILE:LINE`, never the payload.
- **Privacy.** No files are created; images exist only in memory, in the
  frames and the engine. Neither recognised text nor image bytes ever reach
  stderr or the logs.
- **What the parent holds the server to** (`scand`'s `src/reader/engine.rs`).
  It starts the canonical path of the program (a regular executable owned by
  the user or root, not writable by group or others, in a directory with the
  same properties) in a new process group with only `HOME`, `TMPDIR` and
  `USER` in its environment. A frame that repeats a key in one JSON object is
  a protocol failure. The hello must carry all three `limits` as positive
  integers and `max_items` at least the reader's batch size; the parent then
  never sends more items, bigger items or bigger requests than the smaller of
  the server's limits and its own (an item over the item limit fails alone,
  as an image error). A reply item must have exactly one of `text` and
  `error` as a string (`detail` a string if present, `exiting` a boolean if
  present). The parent holds at most one frame from the server that it has
  not asked for: a frame that arrives before the request is completely
  written, or a frame no request asked for, is a protocol failure. One
  deadline covers both writing the request (non-blocking) and reading the
  reply; on any failure the parent kills the process group and reaps the
  leader (never signalling the group after the leader is reaped), and a
  reply with `"exiting": true` makes it discard the server, as after a
  crash. All servers are killed and reaped when `scand` ends.

Tests: `tests/serve_protocol.rs` runs the loop with an in-memory reader and
writer and a fake handler (framing, limits, bad requests followed by a valid
one, id mapping, one handler call per request with the item bytes moved in,
a panicking handler: reply with `exiting`, nothing more read, status 3,
model hash); `tests/serve_gpu.rs` spawns the binary with only `HOME`,
`TMPDIR` and `USER` in its environment (`env_clear`; Metal needs nothing
more), sends two batches, the first with an item declaring 50000 x 50000
and a 214:1 strip that must fail alone as `image` errors, and checks each
text against the in-process library call for the same crops and options.
It fails without the model unless `ENGINE_SKIP_GPU_TESTS=1`, which prints
`SKIPPED:` and passes; `tests/parity.rs` does the same for missing dumps.

## 7. Generic features dropped

Dropped because the use is fixed (one prompt, greedy, crops in a batch):

- Chat template and tokenizer encoding: the prompt is two constant id
  arrays plus the image-token run. Only a decode-only tokenizer remains.
- Sampling: no temperature, top-k/p, repetition penalty, logit processors,
  or stop strings. Greedy argmax and EOS (id 2) only.
- Logits beyond what argmax needs: prefill computes `lm_head` only on each
  sequence's last row (mlx-vlm computes it for every prompt row, about
  0.8 TFLOP wasted on the 12-block page). Only token ids come back to the CPU;
  logits stay on the GPU (except in the parity test).
- Video and multi-image prompts, temporal grid t > 1, image-token placement
  anywhere but after the 5-token prefix.
- Streaming output, chunked prefill, prompt caching across requests,
  speculative decoding, beam search.
- Dynamic shapes beyond the model's: hidden sizes, heads, group size and bit
  width are compile-time constants; the config is checked against them and
  the engine refuses anything else.
- Generic dtype paths: bf16 activations, f32 accumulation and MLX 8-bit
  affine weights (plus the dense bf16 fc2) only.
- Padding and size buckets: crops are packed back to back with per-crop
  attention ranges, so no padded tokens are computed. Buckets would only
  help a fixed-shape kernel, which this engine does not need.
- Shared-prefix KV reuse: not implemented, because only the 5 tokens before
  the image are shared (the instruction `OCR:` follows the image). It would
  save 5 of about 300 prompt tokens per crop.
- HTTP API, model download, and model-format conversion. (A minimal
  stdin/stdout server exists, `paddle-serve`: see "Server protocol".)

Kept from the generic design: the real `smart_resize` with `min_pixels` and
`max_pixels`, Pillow-exact resampling, and mlx-vlm's exact rounding points,
because output must stay token-identical to the reference.

## 8. Findings that contradict the brief

1. "mlx-vlm ignores `max_pixels`": not true for mlx-vlm 0.8.3 / MLX 0.32.5
   (installed from PyPI). Its paddleocr_vl processor applies `smart_resize`
   with `min_pixels` 112896 and `max_pixels` 1003520 from
   `preprocessor_config.json`; the whole page becomes 868 x 1120 (4960
   patches), and the engine reproduces its pixel values exactly.
2. `max_pixels = 1280*28*28` and `max_new_tokens = 512`: confirmed (the model
   card's value and this model's `preprocessor_config.json`).
3. Input is "a cropped region with a task prompt": confirmed; the prompt
   template puts the image first and the task (`OCR:`) after it, so the
   shareable prefix is only 5 tokens.
4. mlx-vlm `batch_generate` does not work for this model: its processor
   stacks same-size images as temporal frames of one image (grid t = N), and
   generation then fails with an IndexError. Sequential `generate` works.
5. mlx-vlm's position-embedding interpolation is not PyTorch's: when
   upsampling the 27x27 table it extrapolates the first row and column
   (no clamp at 0). The HF model uses PyTorch `F.interpolate`
   (align_corners=False, clamped). The engine implements PyTorch semantics.
   On every input tested (8 synthetic + 12 page blocks) greedy tokens are
   identical either way, so the deviation is harmless in practice.
6. Pillow version matters: Pillow 13 changed the pass order of separable
   resampling (vertical first when the image shrinks vertically more than
   twice as much). The engine follows Pillow 13 (bit-exact on all inputs).
   LM Studio bundles its own Python and Pillow; if those differ, LM Studio's
   pixels can differ slightly from mlx-vlm's.
7. LM Studio figures: on a quiet GPU the whole page takes 2.17 s (brief:
   2.9 s). Four concurrent whole pages measured 6.83 s (brief: 5.8 s), but
   that run was on a contended GPU and was not repeated. mlx-vlm decodes at
   390 tok/s on a quiet GPU (brief, for LM Studio: 277 tok/s; 275 measured
   here under contention).
8. On a single sequence (the whole page), mlx-vlm is already near what this
   engine reaches; the engine's advantage exists only for many crops at once.

## 9. Opportunities, ranked

Gains are per page of the test letter (12 blocks) unless stated otherwise.
"Measured" means a before/after on the same input in this crate (minimums);
"expected" is an estimate with its reasoning.

### Done in this crate (measured)

| change | before | after |
|---|---|---|
| Batched greedy decode of all crops (one step per token position, rows dropped as they hit EOS) instead of one crop at a time | mlx-vlm 1.03 s, 404 sequential steps | 0.39 s, 125 steps |
| Packed prefill of all prompts, `lm_head` only on each sequence's last row | mlx-vlm 0.35 s | 0.23 s |
| GEMM: full unrolling of fragment loops (without it fragment arrays spill to memory) | 0.32-0.44 TFLOP/s | 9.5-10.5 TFLOP/s (MLX on the same shapes: 9.0 q8, 10.9 bf16) |
| Vision attention: 64 queries per threadgroup, bf16 K/V tiles with 16-byte loads | vision + projector 2.57 s | 1.72 s |
| Decode attention split over 64-key chunks plus a merge pass | decode 0.469 s (8 synthetic crops) | 0.209 s |
| Decode GEMV for 3+ rows: 4 outputs x 4 rows per simdgroup (`qmvb4_4`), so one weight load serves 4 rows; same lane partition and summation order as `qmv`, bit-identical output (checked by `bench qmv`) | per-kernel at 32 rows (min of repeats, load not recorded): q 82, k 37, o 110, gate 110, down 160 us, `lm_head` 3.05 ms; loaded re-run: k 48, o 505, gate 190, down 321 us, `lm_head` 4.56 ms | q 46, k 10, o 47, gate 67, down 64 us, `lm_head` 1.99 ms; loaded re-run: k 22, o 98, gate 150, down 145 us, `lm_head` 3.15 ms |
| Same, whole decode | 12 letter blocks, quiet: 0.721 s; 48 blocks, loaded: 3.01 s | 0.697 s (-3%); 1.33-1.47 s (-51 to -56%) |
| Concurrent-dispatch encoder (q/k/v side by side, gate/up side by side, explicit barriers) and fused `lm_head` + argmax | 12 blocks quiet, serial unfused: 0.697 s; 48 blocks loaded: 1.47 s | concurrent unfused 0.676 s (-3%); concurrent fused 1.33 s (-10%, inside the load noise). Defaults: concurrent + fused (lowest minimum in every comparison, never measurably slower) |
| Overlap: vision of batch k+1 on a second queue during decode of batch k | 16 pages as 4 batches of 48, loaded: 47.8 s; same-round pairs 57.9, 60.3, 110.5, 47.8, 67.6 s | 47.5 s; pairs 51.3, 58.0, 96.3, 47.5, 69.1 s (-1% to -13%, median -4%). Time waiting for vision halves (37 to 21 s); the wall gain is small because decode with 48 rows is now compute-bound too and shares the GPU with vision |
| Multi-page batches and hint-sized KV | 4 pages as 4 one-page batches | one 48-crop batch: decode steps 4 x 260 to 260 |

Tried and rejected (measured, tokens identical in each case):

- Fewer decode dispatches (q/k/v in one GEMV, gate/up/SwiGLU in one, V-cache
  store folded into RoPE: 14 to 9 dispatches per layer): 0.40 s unfused vs
  0.42 s fused. Dispatch count alone is not the decode bottleneck.
- 2-4 GEMV outputs per simdgroup for ONE row (to share input loads): 0.41 s
  vs 0.66 s. The small k/v projections (256 outputs) then get too few
  threadgroups. Sharing weight loads across rows (`qmvb`) is what pays.
- `qmvb` for 1-2 rows: no gain over `qmv` (bandwidth-bound there); `qmv` is
  kept for them.

### Next, ranked by expected gain

1. **Less vision work per page (measured below; adoption is the
   orchestrator's call, nothing is a default).** Vision is about 60% of
   engine time and is compute-bound, so its cost follows the patch count.
   Block crops stay near native 300 dpi (the 12 letter blocks are 14528
   patches; the downscaled whole page is 4960).

   Evidence: 34 synthetic crops from `ref/render_accuracy.sh` (paragraphs at
   8/10/12 pt in Times New Roman, Georgia, Arial, Verdana, Courier New and
   Andale Mono; single lines; address blocks; codes such as `***-**-5336`,
   `K-1`, masked 16-digit numbers, dates, amounts, phone numbers, l/1/I and
   O/0 look-alikes; 7 crops rotated by -1 or 1.5 degrees, 7 saved as JPEG
   q50, 3 both),
   987 words and 6147 characters of ground truth. Errors are word and
   character edit distances after whitespace normalisation, summed over
   crops. All crops in one call (`paddle-read --truth --reps 3`, minimum of
   3), on a quiet GPU; patch counts do not depend on load.

   | option | crops | patches | word errors | char errors | vision GPU s | wall s |
   |---|---|---|---|---|---|---|
   | (a) current rules | 34 | 50540 | 10 | 20 | 5.96 | 8.07 |
   | (b) cap at 200 dpi equivalent (`--scale 0.6667`) | 34 | 28964 | 10 | 20 | 3.12 | 4.80 |
   | (b) cap at 150 dpi equivalent (`--scale 0.5`) | 34 | 23360 | 10 | 20 | 2.44 | 3.94 |
   | (c) `min_pixels` / 2 | 34 | 47844 | 11 | 33 | 6.20 | 8.31 |
   | (c) `min_pixels` / 4 | 34 | 47720 | 11 | 33 | 5.95 | 8.05 |
   | (c) `min_pixels` / 15 | 34 | 47720 | 11 | 33 | 7.05 | 9.45 |
   | (d) tall blocks cut into pieces of at most 4 lines | 52 | 53872 | 10 | 20 | 6.68 | 8.70 |
   | (d) pieces of at most 8 lines | 39 | 51728 | 10 | 20 | 6.92 | 9.24 |
   | (b) 200 dpi + (c) `min_pixels` / 4 | 34 | 19936 | 9 | 22 | 2.36 | 3.97 |

   `--scale X` caps each crop at X^2 of its own pixel count before
   `smart_resize`; `min_pixels` still applies after the cap, so a crop whose
   capped size would fall below it (single words, short lines) keeps the
   size it gets with no `--scale`; only crops that stay above `min_pixels`
   after the cap shrink. (d) pieces are cut between lines by the renderer
   and their texts joined with a newline before scoring.

   `***-**-5336` in three crops (Courier New alone; Times New Roman in a
   sentence; Arial in a sentence, rotated 1.5 degrees, JPEG q50): the serif
   and the rotated sans crops read exactly under every option. The Courier
   crop reads `***–**–5336` with U+2013 en dashes under (a) and both (b)
   caps.

   What the errors are: under (a) all 10 word errors are on look-alikes
   (5 in the two look-alike crops, where Arial's l and I are the same glyph;
   3 Courier O read as 0; the en dashes; `***-***-0072` read with four stars,
   a Georgia crop saved as JPEG q50). Both (b) caps make exactly the same
   errors in the same 7 crops, with the same per-crop counts. Lower
   `min_pixels` changes few patches (block crops at 300 dpi are already above
   it) and makes the model write `***4821` as LaTeX (`\(*^{***}\)4821`).
   Cutting tall blocks changes no output on this set and adds patches (each
   piece is rounded up to whole 28-pixel cells); it cuts decode steps (239 to
   138 at 4 lines) because the longest output gets shorter.

   Reading: (b) is the only option with a large gain. At 200 dpi it has 43%
   fewer patches and 1.7 times less wall time (vision GPU 1.9 times less)
   with errors equal to (a); at 150 dpi 54% fewer patches and 2.0 times less
   wall time, also equal to (a) on this set. (b) with (c) `min_pixels` / 4
   has 61% fewer patches and 2.0 times less wall time, at 9 word and 22 char
   errors. (c) alone saves about 5% and changes output format. (d) is
   neutral; keep it as a way to bound attention memory on very tall blocks.
   This set is clean synthetic text; real scans (blur, noise, faint print) may need the resolution
   more, so a cap needs a check on real pages before it becomes a default,
   and 150 dpi has had less testing than 200 dpi.

   The 12 letter blocks (`$S/letter/block*.png`, 300 dpi) are large enough
   that `min_pixels` never applies. `paddle-read --quiet --reps 3`, minimum
   of 3, quiet GPU:

   | `--scale` | patches | new tokens | vision GPU s | wall s |
   |---|---|---|---|---|
   | none | 14528 | 553 | 1.89 | 3.02 |
   | 0.6667 | 9160 | 544 | 0.96 | 1.94 |
   | 0.5 | 8188 | 544 | 0.82 | 1.76 |

   (`--scale 1.0` caps at each block's own pixel count and rounds down to
   whole cells: 13920 patches.)
2. **Vision GEMM tuning (expected 10-20% of vision, so 6-12% of a job).**
   Not attempted. 10 TFLOP/s now, MLX parity. Larger tiles (64 x 128),
   double-buffered threadgroup loads, and fusing LayerNorm into the
   following GEMM's load are the candidates.
3. **Decode tail (expected small).** With 48 rows the decode is about 12% of
   a job; most of its steps are the tail where one or two long crops run
   alone at about 2.7 ms per step. Batching more pages amortises the tail;
   nothing cheaper is known.
4. **Preallocated buffers (expected 10-30 ms per batch).** Buffers are
   created per batch; wall time exceeds GPU time by about 20 ms.
5. **Preprocessing on the GPU (expected under 0.05 s per page).** CPU
   decode and preprocessing on all cores take 0.03 s for 34 crops and run
   during the previous batch's GPU work. Parity with Pillow's resize must
   stay bit-exact.
6. **Shared prefix (expected about 0).** Only 5 tokens precede the image.

### int8 vs f16 weights: keep int8

- Vision (compute-bound): the q8 GEMM reaches the same throughput as the
  dense bf16 fc2 GEMM (9.5-10.5 vs 10.3 TFLOP/s, measured), so dequantising
  inside the tile load costs nothing visible. f16 weights would not speed it.
- Decode (bandwidth floor): 383 MB per step at int8 vs about 730 MB at
  bf16/f16; the floor would roughly double (1 ms to 1.9 ms per step).
- f16 would need a converted 1.9 GB copy of the weights instead of mapping
  LM Studio's file in place, and would change outputs against the reference.
- The model was exported with these 8-bit weights, so int8 is also the
  accuracy reference; an f16 path would only reproduce a dequantised copy.

## 10. Reproduce

Paths: `E=engine/paddle` in this repo; `S` any scratch directory outside the
repo; `M=~/.lmstudio/models/mlx-community/PaddleOCR-VL-1.8-8bit`. Anything
that touches Metal or MLX must run outside a sandbox.

```sh
# Oracle environment (Python is debt; only for reference dumps and baselines)
uv venv -p 3.12 $S/venv
uv pip install --python $S/venv mlx==0.32.5 mlx-vlm==0.8.3 pillow==13.0.0

# Synthetic inputs (committed) and reference dumps (scratch)
sh $E/ref/render_inputs.sh
$S/venv/bin/python $E/ref/dump_reference.py --out $S/refdump \
    $E/ref/inputs/*.png tests/fixtures/vision/*.png
$S/venv/bin/python $E/ref/dump_reference.py --out $S/jpegdump \
    tests/fixtures/vision/upright.jpg tests/fixtures/vision/rotated.jpg
cd $E && cargo build --release
sh $E/ref/render_letter.sh $E/target/release/bench tests/fixtures/layout/letter.txt $S/letter
$S/venv/bin/python $E/ref/dump_reference.py --out $S/letterdump $S/letter/block*.png
sh $E/ref/render_accuracy.sh $S/acc

# Build, lint, test (GPU tests fail without dumps or model;
# ENGINE_SKIP_GPU_TESTS=1 makes them print SKIPPED and pass instead)
cd $E
cargo clippy --release --all-targets        # clippy::all = deny in Cargo.toml
cargo fmt --check
for d in refdump letterdump jpegdump; do
  PADDLE_REF_DIR=$S/$d cargo test --release -- --test-threads 1 --nocapture
done

# Read crops (text to stdout, timings to stderr); FILE@N gives a length hint
./target/release/paddle-read $S/letter/block00.png@40 $S/letter/block08.png
# Accuracy on the synthetic set, and the vision-reduction options
./target/release/paddle-read --truth --quiet --reps 3 $S/acc/full/*.png $S/acc/full/*.jpg
./target/release/paddle-read --truth --quiet --reps 3 --scale 0.6667 $S/acc/full/*.png $S/acc/full/*.jpg
./target/release/paddle-read --truth --quiet --reps 3 --scale 0.5 $S/acc/full/*.png $S/acc/full/*.jpg
./target/release/paddle-read --truth --quiet --reps 3 --min-pixels 28224 $S/acc/full/*.png $S/acc/full/*.jpg
./target/release/paddle-read --truth --quiet --reps 3 $S/acc/split4/*.png $S/acc/split4/*.jpg

# Timings, interleaved with mlx-vlm (numbers only). OLD_BENCH: a `bench`
# built from an earlier commit, e.g. git archive c344358 engine/paddle into
# $S/orig and cargo build --release --target-dir $S/orig-target there.
zsh $E/ref/bench_rounds.sh $S 5 $S/orig-target/release/bench > $S/rounds.log
awk '!/^#/{k=$1" "$2; if(!(k in m)||$3<m[k]) m[k]=$3} END{for(k in m) print k, m[k]}' $S/rounds.log | sort
./target/release/bench refs $S/letterdump --reps 5 [--pages 4] [--serial] [--unfused]
./target/release/bench qmv 32               # GEMV variants, bit-identity and time
./target/release/bench gemm 4096
# Per-kernel profile (section 6): idle 150 s before each line (thermal);
# each prints per-phase and per-class tables over the 5 measured runs
for v in 0 cb 1; do
  PADDLE_PROFILE=$v PADDLE_PROFILE_TRACE=$S/prof_$v.csv ./target/release/bench refs $S/letterdump --reps 5
  PADDLE_PROFILE=$v ./target/release/bench refs $S/letterdump --reps 5 --scale 0.6667
  PADDLE_PROFILE=$v ./target/release/bench refs $S/letterdump --reps 5 --pages 4
done
# Metal System Trace (Instruments) of one 12-block run
xcrun xctrace record --template 'Metal System Trace' --output $S/paddle.trace \
  --launch -- ./target/release/bench refs $S/letterdump --reps 1
```

The GPU on the development machine is shared. Every figure is a minimum
over repeated runs and is marked quiet or loaded; loaded means were up to 20
times the minimums.

## 11. Shared-crate candidates (with engine/ovis)

`sys.rs` (Metal + mmap wrapper), `weights.rs` (safetensors + MLX q8
descriptors), `num.rs` (bf16 helpers, comparisons), the GEMM kernel and its
host wrapper, and `preprocess.rs` (Pillow-exact bicubic). They are copies
here by instruction; nothing in `engine/ovis` was touched.
