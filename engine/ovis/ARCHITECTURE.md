# OvisOCR2 engine: architecture, baseline, plan

Standalone Rust + Metal inference engine for OvisOCR2 on Apple silicon, built
for one use: whole-page OCR of 300 dpi colour scans (about 2545x3328), the
fixed documented prompt, thinking disabled, greedy decoding, many pages per
call, throughput over latency, deterministic output. Not part of the root
crate. Licence GPL-3.0-or-later.

Status: preprocessing, the vision encoder and the visual-token embedding run
on Metal for a batch of pages and match the reference (see "Parity"). The text
decoder is not implemented yet (see section 6).

## 1. What the model is

The checkpoint (`sahilchachra/ovisocr2-int8-mlx` in the LM Studio store,
`config.json` `architectures = Qwen3_5ForConditionalGeneration`) is a plain
**Qwen3.5-0.8B** vision-language model after OCR post-training (SFT, RL,
on-policy distillation; arXiv 2607.13639). It has **no Ovis visual embedding
table (VET)**: the ViT + merger output rows are written directly into the
token embeddings at the `<|image_pad|>` positions.

- Vision tower: Qwen3-VL style ViT, 12 blocks, width 768. **bf16, not
  quantised** in this file.
- Text model: 24 layers, hidden 1024, hybrid: layers `3, 7, 11, 15, 19, 23`
  are full (softmax) attention, the other 18 are Gated DeltaNet (linear
  attention with a recurrent state). Weights are MLX 8-bit affine.
- Tied embeddings: `lm_head` = `embed_tokens` (quantised, vocab 248320).
- No multi-token-prediction tensors (847 tensors in total).

### 1.1 Preprocessing (exact)

1. Decode JPEG to RGB8.
2. `smart_resize(h, w, factor=32, min_pixels, max_pixels)`:
   `h' = round(h/32)*32`, `w' = round(w/32)*32` (Python `round`, half to
   even); if `h'*w' > max_pixels`, `beta = sqrt(h*w/max_pixels)`,
   `h' = floor(h/beta/32)*32`, `w' = floor(w/beta/32)*32`; if below
   `min_pixels`, `beta = sqrt(min_pixels/(h*w))`, `ceil` instead.
3. Resize with Pillow `BICUBIC` on uint8 (Pillow `Resample.c` fixed point,
   22-bit coefficients, horizontal pass then vertical, clip to 0..255).
4. `x/255`, then `(x - 0.5)/0.5` per channel.
5. Cut into 16x16 patches; temporal patch 2 duplicates the frame. The
   processor emits `[patches, 1536]` in `(C, T, H, W)` order, with patches in
   **merge-block order**: `(block_row, block_col, row_in_block, col_in_block)`
   for 2x2 merge blocks.

Resize limits: the model card uses `min_pixels = 448*448`,
`max_pixels = 2880*2880`. The bundled `preprocessor_config.json` defaults are
different (`65536 .. 16777216`). The engine and the reference use the card.

| input | limits | resized (h x w) | patch grid | patches | image tokens | prompt tokens |
|---|---|---|---|---|---|---|
| 2545x3328 page | card (2880^2) | 3264 x 2496 | 204 x 156 | 31824 | 7956 | 8083 |
| 2545x3328 page | bundled default | 3328 x 2560 | 208 x 160 | 33280 | 8320 | 8447 |

The prompt is 4 prefix tokens + image tokens + 123 suffix tokens (the
documented prompt text, `<|im_end|>`, the assistant header and the empty
think block `<think>\n\n</think>\n\n`). The ids are in `src/prompt.rs`.

### 1.2 Vision encoder (per page, N = patches)

| step | op | weights (dtype, shape) |
|---|---|---|
| patch embed | Conv3d 2x16x16 stride = patch, as GEMM [N,1536]x[1536,768] + bias. Both temporal frames are equal, so the engine folds the two temporal kernel halves into one [768,768] f32 matrix | `patch_embed.proj.weight` bf16 [768,2,16,16,3] (O,T,H,W,C), bias bf16 [768] |
| position | add learned table 48x48x768, bilinearly interpolated to the patch grid (`fast_pos_embed_interpolate`), reordered to merge-block order | `pos_embed.weight` bf16 [2304,768] |
| 12 blocks | `x += proj(attn(LN1(x)))`; `x += fc2(gelu_tanh(fc1(LN2(x))))` | per block: `norm1/2` bf16 [768] w+b (LayerNorm eps 1e-6); `attn.qkv` bf16 [2304,768] + [2304]; `attn.proj` bf16 [768,768] + [768]; `mlp.linear_fc1` bf16 [3072,768] + [3072]; `mlp.linear_fc2` bf16 [768,3072] + [768] |
| attention | 12 heads x 64, **full bidirectional over all N patches of the page**, scale 1/8, 2D RoPE on Q and K | |
| RoPE | `inv_freq = 1/10000^(2i/32)`, i = 0..15; angle = `[row*inv_freq, col*inv_freq]` (32), tiled twice to 64; `rotate_half` | |
| merger | LN(768) -> view 4 neighbouring patches as 3072 -> fc1 3072->3072 + GELU (erf) -> fc2 3072->1024 | `merger.norm` bf16 [768] w+b; `merger.linear_fc1` bf16 [3072,3072]+[3072]; `merger.linear_fc2` bf16 [1024,3072]+[1024] |

Output: `[N/4, 1024]` visual tokens per page, written in place of the
`<|image_pad|>` (id 248056) embeddings.

### 1.3 Text decoder (24 layers, hidden 1024)

All projections are MLX 8-bit affine, group 64: `weight` U32 `[out, in/4]`
(byte j of a row is value j, unsigned), `scales` and `biases` bf16
`[out, in/64]`, `w = scale*q + bias`. Norm weights bf16; the MLX conversion
has already folded Qwen3.5's `(1 + w)` RMSNorm offset into them.

Every layer: `h += mixer(RMSNorm(h))`, `h += mlp(RMSNorm(h))`, RMSNorm eps
1e-6. MLP is SwiGLU: `down(silu(gate(x)) * up(x))`, 1024 -> 3584 -> 1024
(`gate_proj`, `up_proj` U32 [3584,256]; `down_proj` U32 [1024,896]).

**Full attention** (layers 3, 7, ..., 23):
- `q_proj` U32 [4096,256] -> 8 heads x (256 query + 256 gate);
  `k_proj`, `v_proj` U32 [512,256] -> 2 KV heads x 256 (GQA 4:1).
- `q_norm`, `k_norm`: RMSNorm over the 256 head dims (bf16 [256]).
- RoPE on the first 64 of 256 dims (partial rotary 0.25), theta 1e7,
  **interleaved MRoPE**, sections [11, 11, 10]: frequency i uses the height
  position if `i % 3 == 1` (i < 33), width if `i % 3 == 2`, else temporal.
- Causal softmax attention, then `out * sigmoid(gate)`, then `o_proj`
  U32 [1024,512] (2048 -> 1024).

**Gated DeltaNet** (the other 18 layers), 16 heads, key/value head dim 128:
- `in_proj_qkv` U32 [6144,256] (q 2048, k 2048, v 2048); `in_proj_z`
  U32 [2048,256]; `in_proj_a`, `in_proj_b` U32 [16,256].
- Depthwise causal conv1d, kernel 4, over the 6144 qkv channels
  (`conv1d.weight` bf16 [6144,4,1]), then SiLU.
- q, k L2-normalised per head; q also scaled by 1/sqrt(128).
- `g = exp(-exp(A_log) * softplus(a + dt_bias))`, `beta = sigmoid(b)`
  (`A_log`, `dt_bias` bf16 [16]).
- Delta rule per head on state S [128,128] (f32):
  `S = g*S; S += beta * k (v - S^T k)^T; o = S^T q`.
- `RMSNormGated(128)`: `rmsnorm(o) * silu(z)` (`norm.weight` bf16 [128]),
  then `out_proj` U32 [1024,512].

Final RMSNorm (`model.norm` bf16 [1024]), `lm_head` = quantised
`embed_tokens` (U32 [248320,256], scales/biases bf16 [248320,16]).

**Positions (MRoPE).** Prefix text tokens 0..3 use t = h = w = index. Image
token (r, c) of the merged grid (th x tw) uses t = 4, h = 4 + r, w = 4 + c.
The suffix continues at `4 + max(th, tw)`. Generation continues from there;
`rope_delta = last + 1 - L` (for the page: `4 + 102 + 123 - 8083`).

**Stop.** `config.json` names `eos_token_id = 248044` (`<|endoftext|>`) but
the chat turn ends with `<|im_end|>` (248046). Stop on either.
The card's `max_tokens` is 16384.

### 1.4 State sizes per page

- Full-attention KV cache: 6 layers x 2 KV heads x 256 x (K + V) x 2 bytes
  = 12 KiB per position at f16; about 100 MiB at L = 8083 + 900.
- Gated DeltaNet state: 18 x 16 x 128 x 128 x 4 bytes = 18.9 MB (f32),
  independent of length; conv state 18 x 3 x 6144.

### 1.5 FLOPs per page (card resolution, N = 31824 patches, L = 8083)

| phase | FLOPs | notes |
|---|---|---|
| ViT attention | 37.3 T | `4 * N^2 * 64 * 12 heads * 12 blocks`; quadratic in patches |
| ViT linear | 5.4 T | qkv + proj + fc1 + fc2 |
| patch embed + merger | 0.24 T | |
| text prefill linear | 8.0 T | `2 * 497M non-embedding params * L` |
| text prefill attention | 1.6 T | 6 causal layers, 8 heads x 256 |
| decode | 1.5 G per token | weight-read bound: about 0.8 GB of int8 weights + KV per step |

The vision encoder is about 80% of all arithmetic per page, and its attention
is quadratic in the patch count: halving the pixel count cuts it by 4x.

## 2. Baseline (mlx-vlm 0.8.3, mlx 0.32.5, M3 Max)

**The GPU was shared during every measurement** (another agent ran Metal
benchmarks in parallel). All times are the minimum over runs; the spread
between runs was 10-60%. Comparisons that matter were run back to back in
the same window.

### 2.1 mlx-vlm, one page per call, card resolution (7956 image tokens, prompt 8083)

Per-phase loop in `ref/ovis_ref.py bench` (bf16 vision, int8 text, greedy,
`mx.async_eval` pipelined decode), min of 3 runs:

| page | decode JPEG | preprocess | vision | embed | prefill | decode | total |
|---|---|---|---|---|---|---|---|
| letter (332 tokens) | 0.014 | 0.130 | 4.74 | 0.017 | 1.63 (4950 tok/s) | 1.69 (197 tok/s) | 8.3 s |
| dense (686 tokens) | 0.017 | 0.132 | 4.70 | 0.018 | 1.63 | 3.49 (197 tok/s) | 10.1 s |
| codes (211 tokens) | 0.012 | 0.124 | 5.37 | 0.017 | 1.77 | 1.99 (106 tok/s, contended) | 10.1 s |

Stock `mlx_vlm.generate` on the same inputs: 7.6 s (letter), 9.1 s (dense),
9.4 s (codes) wall; peak memory 3.2 GB. Model load 0.87 s. The manual loop
peaks at 7.7 GB because it keeps the vision output alive for inspection.

Where the time goes (letter page): vision 57%, prefill 20%, decode 20%,
CPU preprocessing 2%.

MLX's fused attention alone on the ViT shape (12 heads x 31824 x 64, one
block) measured 0.277-0.29 s in quiet windows (10.7-11.3 TFLOP/s), and
0.35-0.54 s in contended ones.

**mlx-vlm `batch_generate`, 3 pages in one call** (card resolution): 45.2 s
wall, 15.1 s per page, peak 5.2 GB; prompt processing 1124 tok/s, generation
54 tok/s aggregate. Batching is **slower** than one page at a time here, and
**not deterministic across batch size**: the dense page's text differs from
the single-page greedy run (3755 vs 3754 characters); letter and codes match.

### 2.2 LM Studio (`ovisocr2-mlx`, temperature 0, documented prompt)

Each request used a fresh one-pixel-modified copy of the page, because
LM Studio memoises vision features and prompt caches: an identical repeat
request returned in 1.8 s.

| page | wall s, first runs (5 copies each, min / max) | tokens |
|---|---|---|
| letter | 2.57 / 13.97 | 333 |
| dense | 3.86 / 15.30 | 687 |
| codes | 2.08 / 2.73 | 343 |

LM Studio's `usage.prompt_tokens` reports 128: it excludes image tokens, so
its resolution is not reported. **Its output matches mlx-vlm at
`max_pixels = 2048^2 = 4194304` (4015 image tokens), not the card's
`2880^2`**: on the codes page LM Studio's text is identical to the 4194304
sweep text and differs from every other setting; the letter and dense texts
are identical at both. LM Studio's ~2.1-3.9 s per page is therefore at about
half the card's pixel count, and is not a like-for-like comparison with the
card-resolution numbers above.

### 2.3 Resolution sweep (mlx-vlm, synthetic pages)

| max_pixels | patch grid | image tokens | vision s | prefill s | letter text | dense text | codes text |
|---|---|---|---|---|---|---|---|
| 16777216 (bundled default) | 208x160 | 8320 | 4.16 | 1.53 | = card | = card | = card |
| 8294400 (card, 2880^2) | 204x156 | 7956 | 3.96 | 1.46 | card | card | card |
| 4194304 (2048^2) | 146x110 | 4015 | 1.15 | 0.69 | = card | = card | differs (0.76 similar) |
| 2359296 (1536^2) | 108x82 | 2214 | 0.42 | 0.37 | = card | = card | differs (0.98) |
| 1638400 | 90x68 | 1530 | 0.24 | 0.26 | = card | 0.9999 | differs (0.98) |
| 1048576 (1024^2) | 72x54 | 972 | 0.13 | 0.18 | = card | 0.9999 | differs (0.98) |
| 589824 (768^2) | 54x40 | 540 | 0.065 | 0.10 | = card | 0.9999 | differs (0.98) |

Decode time does not change with resolution (same output length). The
codes page carries masked identifiers. Printed shapes (asterisks-asterisks-
digits) versus the page's `***-**-5336` and `****-****-****-7781`:

| max_pixels | SSN-like field as printed | card-number field |
|---|---|---|
| 16777216, 8294400 | `***-***-5336` (one extra asterisk) | printed as `____` (lost) |
| 4194304 | `****-***-5336` (whole page rendered as an HTML table) | `****-****-****-7781` (correct) |
| 2359296 | `***-***-5336` | correct |
| 1048576, 1638400 | `****-***-5336` | correct |
| 589824 | `****-5336` | correct |

No setting reproduced `***-**-5336` exactly. Lower resolution is not simply
worse here: the card resolution lost the card number that the lower settings
kept.

## 3. Engine slice (this crate)

### 3.1 Layout

| file | role |
|---|---|
| `src/sys.rs` | The only `unsafe` module: mmap of the safetensors file, Metal device/queue/library, zero-copy no-copy buffer over the mapping, pipeline cache, command buffers with GPU timestamps, dispatch helper. Every `unsafe` block has a `// SAFETY:` comment. Structure follows erisinky's Metal wrapper (credited in the file). |
| `src/weights.rs` | safetensors header parser and tensor table over the mmapped file (no copies); dtype/shape checks. |
| `src/config.rs` | `config.json`; rejects any architecture other than the one implemented. |
| `src/preprocess.rs` | JPEG decode, `smart_resize`, Pillow-exact bicubic resize (fixed point), normalise, patchify in merge-block order, position-table interpolation, 2D RoPE angles. CPU, one thread per page. |
| `src/prompt.rs` | Fixed prompt ids and MRoPE positions for a grid. |
| `src/vision.rs` + `src/kernels/vision.metal` | ViT + merger + token embedding on Metal for a batch of pages sharing one grid. |
| `src/refdump.rs`, `tests/parity.rs` | Reference-dump reader and the parity tests. |
| `src/bin/bench.rs` | Per-phase timings, per-op profile, optional dump of visual tokens. |

Kernels: tiled GEMM with bias, residual and GELU epilogues (f32, and an
f16-operand variant with f32 accumulation reading bf16 weights directly);
LayerNorm; RoPE + head split; flash attention with scores, softmax and
accumulator in registers (structure after MLX's steel attention); quantised
embedding lookup with the visual-token scatter. `Precision::Mixed` (default)
uses f16 operands; `Precision::F32` is the reference-precision path.

### 3.2 Parity (against mlx-vlm with all parameters widened to f32)

Error metric: `max|engine - ref| / max|ref|` per stage (rms in brackets).
Inputs are the reference's own pixels, so each stage is isolated; the 3 pages
run as one batch.

| stage | F32 path | Mixed path (default) | mlx-vlm bf16 path, for scale |
|---|---|---|---|
| pixels (PNG) | bit-exact | bit-exact | |
| pixels (JPEG, engine decoder) | up to 6/255 on 0.1-0.5% of values (zune-jpeg vs libjpeg-turbo) | same | |
| patch_embed | 8e-7 .. 2e-6 | same | |
| block 0 | ~2e-6 | 3.3e-4 | |
| 12 blocks (pre-merger residual, outliers to 2.9e3) | 2.9e-5 .. 5.3e-4 | 8e-3 .. 5e-2 | |
| vision_out | 6e-6 .. 8.9e-5 | 2.4e-3 .. 1.6e-2 (rms 1.7e-4 .. 2.2e-4) | 5e-2 .. 1.7e-1 (rms 2.8e-3 .. 4.1e-3) |
| inputs_embeds | as vision_out | as vision_out | |

Test tolerances: F32 2e-3 on every stage; Mixed 3e-2 on outputs, 6e-2 on the
pre-merger residual.

**End-to-end tokens.** The engine's Mixed visual tokens for the three pages
(engine preprocessing from the JPEG, engine JPEG decoder) were fed into
mlx-vlm's text decoder (`ovis_ref.py crossdecode`). Greedy output was
**token-identical** to mlx-vlm's own run on all three pages (333, 687 and 212
tokens).

### 3.3 Timings

Final measurement, one 2545x3328 page, card resolution, GPU seconds from
command-buffer timestamps, min of 5 runs (shared GPU, see section 2):

| phase | engine Mixed | engine F32 | mlx-vlm (same page, section 2.1) |
|---|---|---|---|
| load (mmap, no copy) | 0.05 s | 0.05 s | 0.87 s |
| JPEG decode (CPU) | 0.012 | 0.014 | 0.014 |
| resize + patchify (CPU) | 0.107 | 0.116 | 0.130 (preprocess) |
| patch embed | 0.050 | 0.052 | in vision |
| 12 ViT blocks | 4.46 | 15.2 | in vision |
| merger | 0.027 | 0.28 | in vision |
| **vision total** | **4.54** | 15.6 | 4.74 |
| token embedding + scatter | 0.0002 | 0.0002 | 0.017 |

Per ViT block (Mixed, one page): attention 0.306 s (82%), fc1 + GELU 0.022,
fc2 0.020, qkv 0.015, proj 0.005, LayerNorm x2 0.001, RoPE + split 0.001.
MLX's fused bf16 attention on the same shape, run right after: 0.2815 s. The
f16-operand GEMMs run at 6.6-7.4 TFLOP/s; the attention at 10.2 TFLOP/s.

Three pages in one batch: 5.6 s per page for the blocks (attention 0.37 s
per page per block). Batching does not help the vision encoder: it is
compute bound and attention is per page.

Before/after for the kernels changed in this work (same page, GPU s per
block, min of runs):

| change | before | after |
|---|---|---|
| f16-operand GEMM (vs f32 simdgroup GEMM) | qkv 0.159, fc1 0.193, fc2 0.197 | 0.015, 0.022, 0.020 |
| attention: threadgroup-staged softmax (f32) -> register softmax, unrolled, f16, 64 queries per threadgroup | 0.618 | 0.306 |
| step that mattered most: full unrolling of fragment loops | 0.913 (not unrolled) | 0.320 (unrolled) |
| 12 ViT blocks, one page | 14.74 | 4.46 |

## 4. Ranked opportunities

Seconds are per 2545x3328 page on the M3 Max unless stated. "Measured" means
before/after on the same input; "expected" is an estimate from FLOPs or bytes
moved, not yet built.

| # | opportunity | status | gain per page | notes |
|---|---|---|---|---|
| 1 | Batched greedy decode (all pages of a job in one decode loop, per-row stop) | expected | decode 1.2-3.6 s -> about 0.3-0.6 s | Decode is weight-read bound: each step reads about 0.8 GB of int8 weights for one token at batch 1 (188 tok/s measured). At batch B the weights are read once per step for B tokens; the KV read is about 0.1 GB per page per step. B = 8 gives about 4-6x aggregate tokens/s. |
| 2 | Input resolution | measured (mlx-vlm) | 3.5-4 s at 4015 tokens; 4.9 s at 2214 tokens | Section 2.3. Vision attention is quadratic in patches. Text identical on 2 of 3 synthetic pages down to 2214 tokens; the codes page changes. Reserved for the orchestrator; needs an accuracy check on real pages. |
| 3 | Prefill on f16 tensor tiles (dequantise int8 to f16 once at load, or in the GEMM tile loader) | expected | prefill 1.6-1.8 s -> about 1.0 s | Prefill is compute bound (8 TFLOP linear). The engine's f16-operand ViT GEMMs already reach 6.6-7.2 TFLOP/s (measured); at that rate the linear part is about 1.2 s and the 6 attention layers about 0.25 s. |
| 4 | Vision encoder | measured (engine) | 4.54 s vs mlx-vlm 4.74 s: about 4%, within run-to-run noise | Engine attention 0.295-0.306 s/block vs MLX fused attention 0.28-0.29 s on the same shape and window. Remaining: fuse rope_split into the qkv GEMM epilogue, LayerNorm into the GEMM prologue, and run two pages' blocks back to back to hide tails. Expected 5-10%. |
| 5 | Fused lm_head + argmax in decode | expected | about 30% of each decode step | `lm_head` is 254M of the 751M parameters read per step. A fused int8 GEMV + argmax returns one int per row instead of 248320 logits. |
| 6 | Overlap CPU preprocessing with GPU work | expected | 0.15 s | JPEG decode + resize + patchify is 0.12-0.16 s per page on the CPU (parallel per page); pipelining hides it. |
| 7 | Shared-prefix prefill | expected | none | Only 4 tokens precede the image; the 123 prompt tokens come after it and depend on it. Not worth building. |

**int8 vs dequantise-to-f16.** For decode (bandwidth bound), keep int8: f16
weights would double the bytes per step (about 1.5 GB vs 0.8 GB). For prefill
(compute bound, 8083 rows per page), dequantising tiles to f16 inside the
GEMM loader costs no extra memory and lets the f16 simdgroup path run at the
measured 6.6-7.2 TFLOP/s; a one-time f16 copy of the text weights would cost
about 1.5 GB. The vision tower is already bf16 in the file; the engine runs
it with f16 operands and f32 accumulation (parity below).

**Generic-runtime features this use lets the engine drop.**
- Sampling, temperature, repetition penalties: greedy argmax only.
- Tokeniser encode and chat templating: the prompt is fixed ids (`src/prompt.rs`); only a detokeniser is needed.
- Variable image counts and sizes inside one batch: one page per sequence; pages of one job share a grid (all scans are the same size).
- Video and the temporal axis of the ViT: folded into the patch weights.
- Paged KV cache, prompt cache, speculative decoding, MTP heads (absent in this file anyway), MoE.
- Streaming output, stop strings: stop on token ids 248044 and 248046 only.
- Thinking mode: the empty think block is part of the fixed prompt.

## 5. Reproduce

All Metal and MLX commands must run outside the Claude sandbox (the sandbox
hides the GPU). `S` is the scratch directory; nothing below writes into the
repository except `cargo` into `target/`.

```sh
S=$TMPDIR/engine-ovis
cd engine/ovis

# Synthetic 2545x3328 pages (ImageMagick; committed outputs in ref/fixtures)
sh ref/render_pages.sh

# Throwaway Python oracle (debt: delete once the engine decodes on its own)
uv venv $S/venv --python 3.12 && uv pip install --python $S/venv mlx-vlm==0.8.3 mlx==0.32.5
F=ref/fixtures; V=../../tests/fixtures/vision
# writes $S/refdump/{bf16,f32}/<image>/{*.f32,*.i32,index.json,text.md}
$S/venv/bin/python -I ref/ovis_ref.py dump $V/upright.png $V/rotated.png $V/upright.jpg $V/rotated.jpg \
  $F/page_letter.jpg $F/page_dense.jpg $F/page_codes.jpg --out $S/refdump --f32

# mlx-vlm baseline (per phase, single and batch_generate) and LM Studio
$S/venv/bin/python -I ref/ovis_ref.py bench $F/page_letter.jpg $F/page_dense.jpg $F/page_codes.jpg \
  --runs 3 --batch 3 --ref $S/refdump/bf16 --out $S/bench_mlx.json
$S/venv/bin/python -I ref/ovis_ref.py lmstudio <one-pixel-modified copies> --runs 1 --out $S/bench_lmstudio.json
$S/venv/bin/python -I ref/ovis_ref.py sweep $F/page_*.jpg --max-pixels-list 16777216 8294400 4194304 2359296 1638400 1048576 589824 \
  --ref $S/refdump/bf16 --out $S/sweep.json
$S/venv/bin/python -I ref/ovis_ref.py sdpa       # MLX fused attention on the ViT shape

# Engine: tests (parity needs the dumps above), lints, bench
cargo test --release -- --nocapture --test-threads 1
cargo clippy --release --all-targets && cargo fmt --check
./target/release/bench --runs 5 --profile ref/fixtures/page_letter.jpg
./target/release/bench --runs 5 --profile --pages 3 --dump-vision $S/vis_mixed $F/page_letter.jpg $F/page_dense.jpg $F/page_codes.jpg

# End-to-end token check of the engine's visual tokens through mlx-vlm's decoder
$S/venv/bin/python -I ref/ovis_ref.py crossdecode $F/page_letter.jpg $F/page_dense.jpg $F/page_codes.jpg \
  --vision-dir $S/vis_mixed --ref $S/refdump/bf16
```

`OVIS_MODEL_DIR` overrides the model directory (default: the LM Studio store,
opened read-only); `OVIS_REF_DIR` overrides the dump directory.

## 6. Next

In order; each step ends at a tested boundary with token identity against
mlx-vlm on the synthetic pages (`refdump/*/tokens.i32`).

1. **Text decoder, prefill.** int8 GEMM with f16 tile dequantisation
   (expected about 1.0-1.2 s per page vs mlx-vlm 1.63 s), RMSNorm, the 6
   full-attention layers (causal flash attention, head dim 256, GQA 4:1,
   interleaved MRoPE, sigmoid gate), and the 18 Gated DeltaNet layers in
   chunked form (chunk 64: intra-chunk with matrix products, f32 state
   between chunks). Parity: `layer0_out`, `layer3_out`, `layer23_out`,
   `first_logits` dumps already exist.
2. **Batched greedy decode.** One loop over all pages of a job: int8 GEMV
   batched across rows, per-row KV cache (f16) and DeltaNet state (f32),
   fused `lm_head` + argmax, per-row stop on 248044/248046 with compaction,
   token buffer resident on the GPU, two command buffers in flight. Expected
   decode cost 0.3-0.6 s per page at 8 pages (vs 1.7-3.5 s).
3. **Detokeniser** (byte-level BPE decode table from `tokenizer.json`), and
   the card's repetition cleanup for outputs over 8000 characters.
4. Expected whole page at card resolution, 8 pages per job: vision 4.5 +
   prefill about 1.1 + decode about 0.5 = **about 6 s per page vs 8.3-10.1 s
   for mlx-vlm one page at a time** (25-40%). At 2048^2 pixels, about 2.5 s
   per page. These are estimates, not measurements.

Python (`ref/ovis_ref.py`) is debt: it exists only as the reference oracle
and should be deleted once the engine produces tokens on its own and the
dumps are frozen.
