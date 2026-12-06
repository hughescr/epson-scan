# PaddleOCR-VL 1.8 engine (Rust + Metal)

A from-scratch inference engine for one job: greedy OCR of many block crops
of scanned pages with the fixed prompt `OCR:`, the whole batch at once, on an
Apple M3 Max shared with other GPU work. Licence GPL-3.0-or-later; the Metal
wrapper shape and several techniques follow erisinky
(https://github.com/Eriskii/erisinky, GPL-3.0).

Model: `mlx-community/PaddleOCR-VL-1.8-8bit` as stored by LM Studio
(`~/.lmstudio/models/mlx-community/PaddleOCR-VL-1.8-8bit`, read-only, mapped
in place). 0.9 B parameters: a SigLIP-style vision tower (27 layers), a 2x2
patch-merging projector, and an ERNIE-4.5-0.3B-style decoder (18 layers).

## 1. Forward pass, exactly as implemented

All activations are bf16 between kernels; every kernel accumulates in f32.
Rounding points match MLX 0.32.5 / mlx-vlm 0.8.3 (section 3), because the
parity target is mlx-vlm's greedy output.

### 1.1 Preprocessing (CPU, `src/preprocess.rs`), bit-exact with mlx-vlm

1. Decode the crop to 8-bit RGB (today: PNG or PPM; JPEG is section 7).
2. `smart_resize(h, w)` with factor 28 (patch 14 x merge 2):
   `h' = round(h/28)*28`, `w'` likewise (Python round, half to even); if
   `h'*w' > max_pixels = 1003520` (= 1280*28*28) scale down by
   `beta = sqrt(h*w/max_pixels)` with floor; if `< min_pixels = 112896`
   (= 144*28*28, from `preprocessor_config.json`) scale up with ceil.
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
per token slot (18 KB per token); the engine reserves `prompt + 512` slots
per sequence.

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

- `src/sys.rs`: the only `unsafe` module: mmap (read-only, shared, 16 KiB
  pages), Metal device/queue/pipelines (objc2-metal), no-copy buffer over the
  mmap, shared buffers, command batches, per-kernel profiling
  (`PADDLE_PROFILE=1`).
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
- `src/bin/bench.rs`: per-phase timings; `tests/parity.rs`: parity tests.

Kernels: tiled GEMM (64x64x32, bf16 threadgroup tiles, simdgroup 8x8 MMA,
fused bias/GELU/residual epilogue; q8 weights dequantised in the tile load);
flash attention for the vision tower (64 queries x 1 head per threadgroup,
per-crop key range); causal prefill attention (GQA); split-key decode
attention (64-key chunks + merge pass); batched GEMV for decode in q8 with
fused q/k/v and fused gate/up/SwiGLU; RMSNorm/LayerNorm; RoPE kernels; row
argmax.

### Parity (tests/parity.rs; every crop of a set in ONE batch)

Reference: `ref/dump_reference.py` (mlx-vlm 0.8.3 with PyTorch-style
position interpolation). Two input sets: the 8 committed synthetic/fixture
crops, and (scratch only, never committed) the 12 blocks of the private test
page.

| stage | gate | 8 synthetic crops | 12 page blocks |
|---|---|---|---|
| pixel values | bit-exact | 0 mismatches | 0 mismatches |
| prompt ids, detokenised text | exact | equal | equal |
| patch + position embedding | rel-RMS <= 0.001 | 0.00002 | 0.00000-0.00008 |
| vision layer 0 | rel-RMS <= 0.01 | ~0.003 | 0.0022-0.0024 |
| vision output | rel-RMS <= 0.1, mean row cosine >= 0.99 | 0.011-0.064 | 0.016-0.040 |
| projector output | same | 0.015-0.075, mean cos >= 0.996 | 0.022-0.052, mean cos >= 0.9979 |
| first-step logits | reported | rel-RMS 0.011-0.027, max abs 0.31 | 0.007-0.067, max abs 0.30 |
| greedy tokens | identical | 258/258, all 8 exact | 404/404, all 12 exact |

The vision tolerance is set by MLX's own bf16 noise: on the same inputs,
mlx-vlm in bf16 differs from mlx-vlm in f32 by rel-RMS 0.011-0.077 at the
vision output and 0.015-0.092 at the projector. Worst-row cosine is reported
but not gated: near-blank background patches amplify rounding through
LayerNorm (worst rows 0.71-0.99, in both the engine-vs-MLX and the MLX
bf16-vs-f32 comparison). The decoder matches more tightly because its GEMV
copies MLX's lane partition and summation order.

### Timings

Apple M3 Max, closing re-measure with the GPU quiet (15:20-15:24 on the
measuring day), minimum of 5 runs after one warm-up; the variation between
runs was under 10% in this window. Test letter (2545 x 3328, 300 dpi), 12
block crops from `tests/fixtures/layout/letter.txt`. Seconds per page.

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

Where the engine's time goes (per-kernel GPU time, profile mode, which runs
each dispatch alone and so overstates small kernels):

- 12 blocks: vision GEMMs 48% (q8 35%, dense bf16 fc2 13%), vision
  attention 19%, decode GEMV 19%, decode attention 8.5%, norms, RoPE and
  the rest 6%.
- Whole page: the 413 single-row decode steps dominate (GEMV 38%, decode
  attention 26%, RMSNorm 8%); vision is 23%.

Reading: on blocks the engine is 1.35x faster than mlx-vlm phases
(3.30 s), 1.26x faster than mlx-vlm `generate` (3.07 s), 1.4x faster than
LM Studio sequential (3.43 s) and 1.14x faster than LM Studio with 4
concurrent requests (2.79 s). The gain comes from batched decode (1.03 to
0.39 s) and packed prefill (0.35 to 0.23 s); the vision tower runs at MLX
speed (1.70 vs 1.82 s). On the whole page, a single sequence, the engine is
not faster: 2.08-2.19 s against mlx-vlm 1.96 s and LM Studio 2.17 s,
because its vision attention is 10% slower on one 4960-patch crop and its
single-row decode step costs the same as MLX's.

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
- A server, HTTP API, model download, and model-format conversion.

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

Tried and rejected (measured, tokens identical in each case):

- Fewer decode dispatches (q/k/v in one GEMV, gate/up/SwiGLU in one, V-cache
  store folded into RoPE: 14 to 9 dispatches per layer): 0.40 s unfused vs
  0.42 s fused. Dispatch count alone is not the decode bottleneck.
- 2-4 GEMV output rows per simdgroup (to share input loads): 0.41 s vs 0.66 s.
  The small k/v projections (256 outputs) then get too few threadgroups.

### Next, ranked by expected gain

1. **Less vision work per page (expected: the largest lever; needs an
   accuracy check, and the region cutting is the orchestrator's call).**
   Vision is 70% of engine time and is compute-bound. Where the work comes
   from: (a) attention is quadratic per crop, so the one 5032-patch block
   costs 3.2 of the page's 4.4 TFLOP of attention; (b) `min_pixels` upscales
   small crops (a 124 x 64 word becomes 612 patches, about 15 times its
   native 40); (c) block crops stay near native 300 dpi, so the 12 blocks are
   14528 patches while the downscaled whole page is 4960. Measured
   consequence: the whole page runs in 2.08 s on the engine against 2.44 s
   for its blocks; 36 single-line crops cost 2.86 s. A cap on patches per
   crop (split tall blocks), or lowering `min_pixels`, would cut vision time
   roughly in proportion, at an unmeasured accuracy cost.
2. **Overlap vision of batch k+1 with decode of batch k (expected about
   -0.3 s per page).** Decode is latency-bound (about 3 ms per step whatever
   the batch up to 32 rows) and leaves most of the GPU idle, while vision is
   compute-bound. Two command queues let decode hide behind vision.
3. **Lower decode step latency (expected 0.39 s to about 0.2 s per page).**
   One step is about 255 dependent dispatches (about 3 ms; the weight-read
   floor is about 1 ms for 383 MB). Options: a concurrent-dispatch encoder
   with explicit barriers so q/k/v and gate/up run side by side (as erisinky
   does); a fused last-layer `lm_head` + argmax that writes only token ids
   (erisinky); GEMV variants tuned per shape.
4. **Batch several pages (measured: decode 0.39 to 0.25 s per page, total
   2.44 to 2.30 s per page with 4 pages in one batch).** Vision does not
   gain (it is already saturated); decode and prefill do. Memory limits
   batch size: the KV cache reserves `prompt + 512` slots per crop (18 KB
   per slot); the caller's per-crop length estimate should replace 512.
5. **Vision GEMM tuning (expected 10-20% of vision).** 10 TFLOP/s now, MLX
   parity. Larger tiles (64 x 128), double-buffered threadgroup loads, and
   fusing LayerNorm into the following GEMM's load could add 10-20%.
6. **Length-sorted scheduling (expected small).** Within one batch, decode
   cost per step depends on the active row count only through chunks of 32
   rows; sorting crops by expected length matters once batches exceed 32
   crops, and for choosing which pages to batch together.
7. **JPEG decode, resize and normalise on the GPU (expected under 0.1 s per
   page).** CPU preprocessing of 12 crops is 0.036 s single-threaded; JPEG
   decode of a 25 MP page is the larger part and is not in this crate yet.
   Parity with Pillow's resize must stay bit-exact; a GPU port of the same
   fixed-point arithmetic can be exact.
8. **Preallocated buffers (expected 10-30 ms per batch).** Buffers are
   created per call today; wall time exceeds GPU time by about 20 ms.
9. **Shared prefix (expected about 0).** Only 5 tokens precede the image.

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

# Build, lint, test (tests print SKIP without dumps or model)
cd $E
cargo build --release
cargo clippy --release --all-targets        # clippy::all = deny in Cargo.toml
cargo fmt --check
PADDLE_REF_DIR=$S/refdump cargo test --release -- --nocapture

# Engine timings (PAGE.ppm: a 300 dpi page as binary PPM)
./target/release/bench refs $S/refdump --reps 5
./target/release/bench page PAGE.ppm ../../tests/fixtures/layout/letter.txt --reps 5
./target/release/bench page PAGE.ppm ../../tests/fixtures/layout/letter.txt --whole --reps 5
./target/release/bench page PAGE.ppm ../../tests/fixtures/layout/letter.txt --pages 4 --reps 3
PADDLE_PROFILE=1 ./target/release/bench page PAGE.ppm ../../tests/fixtures/layout/letter.txt --reps 1
./target/release/bench gemm 4096

# Baselines (numbers only; never prints recognised text)
$S/venv/bin/python $E/ref/bench_mlx.py phases   --page PAGE.jpg --boxes tests/fixtures/layout/letter.txt --reps 5
$S/venv/bin/python $E/ref/bench_mlx.py phases   --page PAGE.jpg --reps 5
$S/venv/bin/python $E/ref/bench_mlx.py generate --page PAGE.jpg --boxes tests/fixtures/layout/letter.txt --reps 5
$S/venv/bin/python $E/ref/bench_mlx.py lmstudio --page PAGE.jpg --boxes tests/fixtures/layout/letter.txt --reps 5
$S/venv/bin/python $E/ref/bench_mlx.py lmstudio --page PAGE.jpg --reps 5

# Token check on real blocks (scratch only; the page is private): cut the
# blocks to PNG in $S, dump them with dump_reference.py, then run the parity
# tests with PADDLE_REF_DIR pointing at that dump.
```

The GPU on the development machine is shared, so every figure here is a
minimum over repeated runs; means were 1.1 to 10 times the minimums while
other agents used the GPU.

## 11. Shared-crate candidates (with engine/ovis)

`sys.rs` (Metal + mmap wrapper), `weights.rs` (safetensors + MLX q8
descriptors), `num.rs` (bf16 helpers, comparisons), the GEMM kernel and its
host wrapper, and `preprocess.rs` (Pillow-exact bicubic). They are copies
here by instruction; nothing in `engine/ovis` was touched.
