# OvisOCR2 engine: architecture, baseline, plan

Standalone Rust + Metal inference engine for OvisOCR2 on Apple silicon, built
for one use: whole-page OCR of 300 dpi colour scans (about 2545x3328), the
fixed documented prompt, thinking disabled, greedy decoding, many pages per
call, throughput over latency, deterministic output. Not part of the root
crate. Licence GPL-3.0-or-later.

Status: the whole pipeline runs on Metal with no Python: JPEG/PNG in, page
text out (`Engine::read_pages`, binary `ovis-read`). Preprocessing, vision
encoder, embedding, text prefill and batched greedy decode match mlx-vlm
(section 3.2): greedy tokens are identical to mlx-vlm's on every synthetic
page tested, for decode batches of 1, 2, 3 and 8, and the detokenised text is
byte-identical. A page's text does not depend on the other pages in its job.
Speed and remaining work: sections 3.3, 4 and 6.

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

1. Decode JPEG or PNG to RGB8. Before any pixel buffer is allocated, and
   before the grid that sizes the prompt and the GPU buffers is computed,
   the size the header declares must pass `check_source_dims`: no zero
   side, no side above 40,000 px, at most 250,000,000 pixels. The decoder
   comes from `ImageReader::into_decoder` and the pixels from
   `DynamicImage::from_decoder`, as in `image::load_from_memory`; `image`'s
   default 512 MiB `max_alloc` still caps the decoders' internal buffers,
   not the output. A page outside the limits fails alone as `Error::Image`.
2. `smart_resize(h, w, factor=32, min_pixels, max_pixels)`:
   `h' = round(h/32)*32`, `w' = round(w/32)*32` (Python `round`, half to
   even); if `h'*w' > max_pixels`, `beta = sqrt(h*w/max_pixels)`,
   `h' = max(32, floor(h/beta/32)*32)`, `w'` likewise; if below
   `min_pixels`, `beta = sqrt(min_pixels/(h*w))`, `ceil` instead.
   `Grid::checked` first applies the processor's aspect rule (mlx-vlm 0.8.3
   `models/qwen3_vl/processing_qwen3_vl.py::_smart_resize_image`, a port of
   transformers `qwen2_vl/image_processing_qwen2_vl.py::smart_resize`):
   `max(h, w) / min(h, w) > 200` is refused (`aspect ratio above 200:1`).
   Within 200:1 the cap needs no one-cell floor once
   `max_pixels >= 200*32^2 = 204800` (the card's 2880^2 included), so the
   grid stays within `max_pixels`. In the narrow band where the processor
   itself would overshoot (a `max_pixels` option just above `min_pixels`:
   the floor, or the `min_pixels` ceil on a thin strip, e.g. 169 x 1 at
   448^2 becomes 5824 x 64) the page is refused instead, so a grid never
   exceeds `max_pixels`. Unit tests sweep sizes around 200:1 against a
   port of the processor and check every accepted grid against
   `max_pixels` at the edges of the option range.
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

Decode time does not change with resolution (same output length). "differs"
for the codes page at 4194304 is mlx-vlm's bf16 path; its f32 path, and the
engine, give the card-resolution text there (section 3.2).

### 2.4 Accuracy against ground truth (6 synthetic pages, documented prompt)

Pages (`ref/render_pages.sh`, ground truth `ref/fixtures/<page>.txt`):
letter, dense (9 pt minutes), codes (K-1 style form), **small** (8 pt
conditions of carriage), **table** (ruled 12-month table of numbers),
**ids** (masked SSNs, 16-digit masked card numbers, a 12-asterisk account
number, `K-1`, dates in three formats, amounts, a percentage, a code).
Metric: word errors (substitutions + deletions + insertions) after removing
Markdown/HTML layout (`src/score.rs`); case, punctuation and every asterisk
count. Engine output with greedy decoding, `ovis-read --truth`; mlx-vlm
output scored with `ovis-wer`.

| page (reference words) | 8294400 (2880^2, card) | 4194304 (2048^2) | 2359296 (1536^2) |
|---|---|---|---|
| letter (196) | 2 | 2 | 2 |
| dense (613) | 0 | 0 | 0 |
| codes (90) | 2 | 2 (mlx-vlm bf16: 1) | 1 |
| small, 8 pt (313) | 2 | 2 | 2 |
| table (113) | 2 | 2 | 2 |
| ids (70) | 4 | 3 | 3 |
| **total (1395)** | **12** | **11** | **10** |

Engine and mlx-vlm texts are identical in every cell except codes at
4194304 (explained in 3.2). The errors, all identical across resolutions
except where noted:
- Space lost before `$` after a word: `remains$250`, `minimum$12.00).`,
  `forward:$23.49.` (one substitution + one deletion each; letter, small,
  table). Also in mlx-vlm's output; a model habit, not resolution.
- Every figure in the 12x5 table, the 8 pt text, dates, amounts, `K-1`,
  `7Q4-X18-KM2` and `19.99% APR`: correct at all three resolutions.
- Masked identifiers, the asterisk question:

| field on the page | 8294400 | 4194304 | 2359296 |
|---|---|---|---|
| `***-**-5336` (codes and ids pages) | `***-***-5336` | `***-***-5336` (mlx-vlm bf16, codes page: `****-***-5336`) | `***-***-5336` |
| `***-**-0418` (ids) | `***-***-0418` | `***-***-0418` | `***-***-0418` |
| `****-****-****-7781` (codes page) | `____` (lost) | `____` (lost) | correct |
| `****-****-****-7781` (ids page) | `*****-*****-*****-7781` | correct | correct |
| `**** **** **** 2290` (ids) | correct | correct | correct |
| `************4410` (ids, 12 asterisks) | `*****4410` | `****4410` | `****4410` |

So `***-**-5336` is **never** printed with the right number of asterisks:
the engine (and mlx-vlm's reference-precision path) prints three in the
middle group instead of two at every resolution tested. The digits are
always right. Asterisk runs of 4 separated by spaces are copied exactly;
longer runs are not. Lower resolution was not worse on any of these pages:
1536^2 had the fewest errors (10 of 1395 words), and the two lower
resolutions keep the 16-digit masked card number that the card resolution
loses or garbles. These are synthetic, clean renders; real scans may differ.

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
| `src/text.rs` + `src/kernels/text.metal` | Text decoder: batched prefill (int8 GEMM, DeltaNet scan, causal flash attention) writing per-page decode slots (KV cache, DeltaNet and conv state), and the batched greedy decode loop. |
| `src/tokenizer.rs` | Byte-level BPE detokeniser from `tokenizer.json`, and the model card's post-processing (strip, image-tag filter, truncated-repeat clean-up; ported from the card, Apache-2.0). |
| `src/pipeline.rs` | `Engine::read_pages`: grouping by grid, waves of decode slots, CPU preprocessing overlapped with GPU work, per-page errors, per-phase timings. |
| `src/score.rs` | Word errors against ground truth (`ref/fixtures/*.txt`) after removing Markdown/HTML layout. |
| `src/refdump.rs`, `tests/parity.rs`, `tests/text_parity.rs`, `tests/detok.rs` | Reference-dump reader and the parity tests (vision, text, detokeniser). |
| `src/bin/ovis-read.rs` | Images to text with per-phase timings, repeat-page determinism check, optional reference and ground-truth comparison. |
| `src/serve.rs`, `src/bin/ovis-serve.rs`, `tests/serve_protocol.rs`, `tests/serve_gpu.rs` | The server protocol (frames, limits, request validation, reply builders, model hash, GPU-free request loop), the long-lived server binary that wires the loop to a loaded `Engine`, and its tests: the protocol over in-memory frames with a fake handler, and one end-to-end test that spawns the binary (section 3.5). |
| `src/bin/ovis-wer.rs` | Word errors of any text file (for example mlx-vlm output) against ground truth. |
| `src/bin/bench.rs` | Per-phase vision timings, per-op profiles of the vision block (`--profile`), text prefill layers and decode steps (`--profile-text`), optional dump of visual tokens. |

Kernels: tiled GEMM with bias, residual and GELU epilogues (f32, and an
f16-operand variant with f32 accumulation reading bf16 weights directly);
LayerNorm; RoPE + head split; flash attention with scores, softmax and
accumulator in registers (structure after MLX's steel attention); quantised
embedding lookup with the visual-token scatter. `Precision::Mixed` (default)
uses f16 operands; `Precision::F32` is the reference-precision path.

Text kernels (`text.metal`):
- Prefill: `qgemm` (64x64x32 tiles; int8 weights dequantised to f16 in the
  tile loader, f32 accumulation; store, residual-add and SwiGLU epilogues),
  `rmsnorm`, DeltaNet causal conv + gates (`gdn_conv`), the sequential packed
  delta-rule scan ported from mlx-vlm's Metal kernel (`gdn_scan`, f32 state),
  `gated_norm`, q/k norm + MRoPE + KV-cache write (`attn_prep`), causal flash
  attention for head dim 256 with the sigmoid-gate epilogue (`attn_prefill`).
  The DeltaNet layers use the sequential form, not the chunked form.
- Decode: int8 matrix-vector products batched over up to 8 rows per
  threadgroup with f32 dequantisation and accumulation (`qmv`, and
  `qmv_pair`, which issues two products of the same input, or gate+up with
  SwiGLU, as one dispatch), single-step conv/delta-rule kernels, split-K
  attention over 256-key chunks plus a combine kernel, and the lm_head fused
  with argmax (`qmv_argmax` + `argmax_reduce`; ties go to the lower id).
- Decode loop (`Text::decode`): rows address their slot through a small
  per-step table, so finished rows drop out (compaction) without moving
  state; buffers are allocated once; the next token never leaves the GPU;
  two command buffers are in flight, so a stop is seen one step late and the
  extra step is discarded.

**Batch invariance.** Every kernel computes a row's values with the same
operations in the same order whatever the other rows are: matrix-vector
products keep one FMA chain per (row, output); attention splits are fixed
256-key chunks, not a function of batch size; the argmax tie-break is fixed.
So a page's tokens do not depend on batch size, position in the job, or the
prefill batch. Tested: identical tokens at decode batch 1, 2, 3 and 8
(`tests/text_parity.rs`); identical texts for repeats of a page at every
position of a 7-page job with prefill batch 2 and 4 decode rows (`ovis-read`).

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

**Text decoder** (`tests/text_parity.rs`; input is the reference's f32
`inputs_embeds`, so the stage is isolated; same metric):

| page (prompt rows) | layer 0 | layer 3 | layer 23 | last-position logits | mlx-vlm bf16 logits vs f32, for scale |
|---|---|---|---|---|---|
| upright, 435 | 6.7e-5 (rms 1.2e-5) | 3.4e-4 | 6.1e-4 (2.7e-4) | 2.5e-4 (1.6e-3) | 4.7e-3 .. 9.1e-3 (rms 2.5e-2 .. 3.4e-2) on these cases |
| rotated, 607 | 8.5e-5 | 2.0e-4 | 5.5e-4 | 2.9e-4 | |
| letter, 8083 | 4.7e-5 (1.0e-5) | 2.1e-4 | 1.0e-3 (2.2e-4) | 2.4e-4 (1.2e-3) | |
| dense, 8083 | 4.4e-5 | 2.9e-4 | 8.6e-4 | 2.4e-4 | |
| codes, 8083 | 4.7e-5 | 1.9e-4 | 1.8e-3 (2.8e-4) | 3.7e-4 (2.2e-3) | |

The engine's prefill is 10-20x closer to the f32 reference than mlx-vlm's
own bf16 path. Test tolerances: 2e-3 for the small cases, 3e-2 for the pages
(three pages in one prefill batch).

**Greedy tokens** (prefill + batched decode, against mlx-vlm's single-page
greedy run; the reference's bf16 and f32 runs give the same tokens):

| decode batch | rows | result |
|---|---|---|
| 2 | upright + rotated (different prompt lengths) | identical, 24 + 24 tokens |
| 1 | letter | identical, 333 tokens |
| 2 | letter, dense | identical |
| 3 | letter, dense, codes | identical, 333 / 687 / 212 |
| 8 | the 3 pages repeated (8 rows) | identical on all 8 rows |

**Detokeniser** (`tests/detok.rs`): the reference tokens of all 14 cases
(7 inputs x bf16/f32) decode to text byte-identical to Hugging Face
`tokenizer.decode`.

**End to end** (`ovis-read`, engine preprocessing from the JPEG, Mixed
vision): raw output text identical to mlx-vlm's on 17 of 18 (page,
resolution) pairs of section 2.3. The exception is the codes page at
`max_pixels = 4194304`: mlx-vlm's default bf16 path renders it as an HTML
table (343 tokens), while the engine prints plain lines (212 tokens). There,
**mlx-vlm's own f32 path gives exactly the engine's text**, and so does the
engine with an f32 vision encoder (`--vision-f32`): the bf16 rounding in
mlx-vlm flips a near-tie; the engine follows the reference-precision result.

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

### 3.4 End-to-end timings (engine vs mlx-vlm)

Seconds per page, min of runs, synthetic 2545x3328 pages (letter 333,
dense 687, codes 212-222 output tokens; mean 411). The GPU was shared with
another agent's continuous benchmark throughout; the table below is the
final back-to-back re-measurement in the quietest window (engine 8-page job
min of 3, engine 1-page job min of 3, mlx-vlm min of 3 per page; mlx-vlm
processes one page per call, so its per-page time is the same for any job
size). Engine GPU phases are command-buffer GPU time; "total" is wall time
of the whole job divided by pages.

| max_pixels | system | CPU prep | vision | prefill | decode | total s/page |
|---|---|---|---|---|---|---|
| 8294400 (card) | mlx-vlm, mean of 3 pages | 0.13 | 4.21 | 1.49 | 2.04 | **8.02** |
| 8294400 | engine, 1-page job (letter) | 0.12 | 5.17 | 1.84 | 1.91 | 9.17 (mlx-vlm letter: 7.58) |
| 8294400 | engine, 8-page job | 0.13 (0.015 not overlapped) | 4.88 | 1.84 | 0.79 | **7.60** |
| 2359296 (1536^2) | mlx-vlm, mean of 3 pages | 0.07 | 0.42 | 0.38 | 1.95 | **2.87** |
| 2359296 | engine, 1-page job (letter) | 0.07 | 0.49 | 0.42 | 1.79 | 2.80 (mlx-vlm letter: 2.46) |
| 2359296 | engine, 8-page job | 0.08 (0.009 not overlapped) | 0.49 | 0.42 | 0.65 | **1.58** |

From the longer, more contended suite (same commands, `timing2.sh` in the
scratch directory; engine 32-page jobs min of 2 without warm-up, decode rows
16): 32 pages at card resolution 9.7 s/page (decode 1.14), at 2048^2
3.9 s/page (vision 1.58, prefill 1.11, decode 1.15), at 1536^2 1.8 s/page
(decode 0.75). mlx-vlm at 2048^2 in that window: vision 1.50, prefill 0.85.
Those windows were 20-50% slower for both systems; compare only within a row
group.

What this shows:
- **Decode** is where batching pays: 0.65-0.79 s per page in an 8-page job
  vs 1.9-2.0 s one page at a time (engine or mlx-vlm). One row alone, the
  engine decodes at 174-185 tok/s vs mlx-vlm's 199-213 tok/s (about 13%
  slower).
- **Vision and prefill** are at best at parity with mlx-vlm: in the final
  window the engine was 15-25% slower on both at card resolution (4.9 vs
  4.2 s, 1.8 vs 1.5 s), 15% at 1536^2. Earlier quiet measurements put the
  vision encoder at parity (section 3.3); the gap is within the spread seen
  on this shared GPU, but no measurement shows the engine faster there.
- **End to end**, an 8-page job is 1.8x faster than mlx-vlm per page at
  1536^2 (1.58 vs 2.87 s) and about 5% faster at card resolution (7.60 vs
  8.02 s), where the vision encoder dominates. A 1-page job is no faster
  than mlx-vlm.
- Resolution dominates everything else: card -> 1536^2 cuts the engine's
  8-page job from 7.6 to 1.6 s per page.

Decode step before/after for the paired products (`bench --profile-text`,
interleaved runs, min of 5, GPU s per step at context 8083):

| rows | separate | paired |
|---|---|---|
| 1 | 0.00572 | 0.00548 |
| 2 | 0.00613 | 0.00588 |
| 4 | 0.00787 | 0.00736 |
| 8 | 0.01112 | 0.01032 |
| 16 | 0.01638 | 0.01664 |

### 3.5 Server protocol (`src/serve.rs`, `src/bin/ovis-serve.rs`)

`ovis-serve [--model-dir DIR]` (default `default_model_dir()`) loads the
engine once and then answers batch requests from its parent on stdin/stdout
until stdin closes. Anything else on the command line prints the usage to
stderr and exits 2. The parent never links the engine (licence boundary):
this protocol is the whole contract. Version 1.

- **Frame.** 4 bytes unsigned big-endian `length`, then a UTF-8 JSON object
  of `length` bytes. A request frame is followed by a payload: the page
  images back to back in item order, each exactly its item's `len` bytes.
  Replies have no payload. Every frame written is flushed.
- **Limits** (constants in `serve`): header 1 MiB (length 0 or above is a
  framing error), 256 items per request, 64 MiB per item, 1 GiB payload per
  request. An item buffer is allocated only after its length passed the limits.
- **Hello** (first frame, once, after the model loaded):
  `{"type":"hello","protocol":1,"engine":"ovis","model":{"dir":"<canonical dir>","hash":"fnv1a64:<16 hex>"},"limits":{"max_items":256,"max_item_bytes":67108864,"max_request_bytes":1073741824}}`.
  If the model cannot be loaded the server writes
  `{"type":"error","id":null,"kind":"load","message":"..."}` instead and exits 1.
- **Model hash.** FNV-1a 64 (basis `0xcbf29ce484222325`, prime
  `0x100000001b3`) over every byte of `<dir>/config.json`, then the first
  `8 + N` bytes of `<dir>/model.safetensors` (N: the little-endian u64 in its
  first 8 bytes; N > 100 MiB is an error), written `fnv1a64:` + 16 lowercase
  hex digits. Computed from the files, not the loaded structures, so the
  parent can compute the same value without loading the model.
- **Request.** `{"type":"read","id":17,"items":[{"id":0,"len":912345},{"id":1,"len":899999}],"options":{"max_pixels":4194304}}`.
  `id`: u64 chosen by the parent. `items`: 1..=256 entries, each `id` a u64
  unique within the request and each `len` a u64 in 1..=64 MiB. `options` is
  optional (`null` is not accepted); the only key is `max_pixels`, an integer
  in 200704..=16777216, which becomes `ReadOptions::max_pixels` (absent: the
  engine default, 2880^2); an unknown key is a bad request. Items are
  JPEG or PNG bytes.
- **Per-item image limits.** Checked from each item's header before its
  pixels are decoded and before the prompt or any GPU buffer is sized from
  it (section 1.1): no side above 40,000 px, at most 250,000,000 pixels,
  aspect ratio at most 200:1, and a resized grid within `max_pixels`. An
  item outside them, or one that does not decode, gets an `image` error with
  the reason in `detail`; the other items of the request are read as usual.
- **One library call per request.** The handler owns the request and reads
  the pages in place from it (no copy). The server calls
  `Engine::read_pages_timed` once with all the pages of the request and
  `ReadOptions { max_pixels, decode_rows: min(16, items), ..ReadOptions::default() }`,
  never per page, so the engine groups pages by grid and fills its decode
  slots across the whole request.
- **Engine panic.** `serve::serve` catches a panic of the handler call. It
  still writes that request's reply, with every item
  `{"id":..,"error":"engine","detail":"engine panicked"}` and the top-level
  field `"exiting": true`, reads nothing more and exits with status 3: a
  panicked engine is not trusted with another request. Replies without a
  panic carry no `exiting` field.
- **Reply.** `{"type":"result","id":17,"seconds":123.4,"items":[...]}`: one
  entry per request item, in request order, each with the request's item `id`
  and exactly one of `"text"` or `"error"` with `"detail"`: `image` (the
  decoder's message or the limit refused), `truncated` (the page did not end
  on a stop token, i.e. `PageText::stopped == false`: no detail, and the
  partial text is not sent), `engine` (the engine's message, or
  `engine panicked`). `seconds` is the wall time of the library call.
  `"exiting": true` only after a panic.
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
- **stderr.** `ovis-serve: model loaded in 0.12 s`, one line per request
  (`ovis-serve: request 17: 32 items, 31 ok, 1 failed, 88.10 s`, with
  `, engine panicked, exiting` appended after a panic) and one per error
  (`ovis-serve: error framing`). A panic hook prints only
  `ovis-serve: internal error at FILE:LINE`, never the payload.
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
more), sends two batches (`max_pixels` 2048^2), the first with an item
declaring 50000 x 50000 and a 201:1 strip that must fail alone as `image`
errors, and checks each text against the in-process library call for the
same pages and options. It fails without the model unless
`ENGINE_SKIP_GPU_TESTS=1`, which prints `SKIPPED:` and passes.

## 4. Ranked opportunities

Seconds are per 2545x3328 page on the M3 Max unless stated. "Measured" means
before/after on the same input; "expected" is an estimate from FLOPs or bytes
moved, not yet built.

| # | opportunity | status | gain per page | notes |
|---|---|---|---|---|
| 1 | Batched greedy decode (all pages of a job in one decode loop, per-row stop) | **built, measured** | decode per page: 1.9 s alone -> 0.79 s (card) / 0.65 s (1536^2) in an 8-page job (section 3.4) | GPU s per step at context 8083 (shared GPU, min of runs): 5.2 ms at 1 row, 7.2 ms at 4, 10.5 ms at 8, 16.2 ms at 16, i.e. 1.0 ms per row-token at 16 rows vs 5.2 ms alone. Attention over the KV cache grows with rows and context; the weight reads do not. |
| 2 | Input resolution | measured (engine and mlx-vlm) | card -> 1536^2: vision 5.0 -> 0.5 s, prefill 1.9 -> 0.43 s per page | Sections 2.4 and 3.4. Accuracy on the 6 synthetic pages was not worse at lower resolution. Reserved for the orchestrator; needs real scans. |
| 3 | Prefill with int8 dequantised to f16 in the GEMM tile loader | **built, measured** | prefill 1.7-1.8 s per page vs mlx-vlm 1.5-1.6 s: no gain (10-20% slower) | Per layer (one page, GPU s): DeltaNet layer 0.062 (GEMMs 0.051 at about 6.8 TFLOP/s, scan 0.008), attention layer 0.087 (attention 0.042). The estimate of about 1.0 s was wrong: mlx-vlm's int8 matmul is already as fast. Further gain needs a faster GEMM (section 6). |
| 4 | Vision encoder | measured (engine) | 4.54 s vs mlx-vlm 4.74 s: about 4%, within run-to-run noise | Engine attention 0.295-0.306 s/block vs MLX fused attention 0.28-0.29 s on the same shape and window. Remaining: fuse rope_split into the qkv GEMM epilogue, LayerNorm into the GEMM prologue. Expected 5-10%. |
| 5 | Fused lm_head + argmax in decode | **built, measured** | lm_head + argmax 0.77 ms per step at 1 row, 1.04 ms at 8 | 254 MB of int8 weights per step at about 330 GB/s: close to the memory bandwidth. Returns one id per row. |
| 6 | Overlap CPU preprocessing with GPU work | **built, measured** | 0.12-0.16 s per page hidden | In an 8-page job only the first page's preparation (0.13 s) is not overlapped. |
| 7 | Paired decode products (qkv+z, b+a, k+v, gate+up with SwiGLU as one dispatch each) | **built, measured** | 4-7% per decode step at 1-8 rows; none measurable at 16 | Same results bit for bit (token parity re-run). Interleaved before/after in section 3.4. |
| 8 | Activations staged in threadgroup memory for decode products (8 simdgroups per threadgroup) | tried, reverted | about 2x slower | Too few threadgroups for N = 1024 outputs, plus barriers. |
| 9 | Shared-prefix prefill | not worth building | none | Only 4 tokens precede the image; the 123 prompt tokens come after it and depend on it. |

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
./target/release/bench --runs 5 --profile-text ref/fixtures/page_letter.jpg   # prefill ops, decode steps per batch size

# Engine end to end: text identical to the reference dump, per-phase timings
./target/release/ovis-read --raw --ref $S/refdump/bf16 $F/page_letter.jpg $F/page_dense.jpg $F/page_codes.jpg
# Job sizes 1 / 8 / 32 (pages cycle through the images; repeats must match)
./target/release/ovis-read --raw --pages 32 --runs 3 --max-pixels 8294400 $F/page_letter.jpg $F/page_dense.jpg $F/page_codes.jpg
$S/venv/bin/python -I ref/ovis_ref.py bench $F/page_letter.jpg $F/page_dense.jpg $F/page_codes.jpg \
  --max-pixels 8294400 --runs 5 --out $S/timing/mlx_8294400.json

# Accuracy against ground truth at three resolutions (section 2.4)
P6="$F/page_letter.jpg $F/page_dense.jpg $F/page_codes.jpg $F/page_small.jpg $F/page_table.jpg $F/page_ids.jpg"
for mp in 8294400 4194304 2359296; do
  ./target/release/ovis-read --raw --truth --max-pixels $mp --out $S/acc/engine_$mp $P6
done
$S/venv/bin/python -I ref/ovis_ref.py sweep $P6 --max-pixels-list 8294400 4194304 2359296 \
  --ref $S/refdump/bf16 --save-text $S/acc/mlx --out $S/acc/mlx_sweep.json
./target/release/ovis-wer $F/page_ids.txt $S/acc/mlx/page_ids_jpg_8294400.md
# mlx-vlm's f32 path on the one page where its bf16 path differs from the engine
$S/venv/bin/python -I ref/ovis_ref.py dump $F/page_codes.jpg --max-pixels 4194304 --out $S/refdump_2048 --f32
./target/release/ovis-read --raw --vision-f32 --max-pixels 4194304 $F/page_codes.jpg

# End-to-end token check of the engine's visual tokens through mlx-vlm's decoder
$S/venv/bin/python -I ref/ovis_ref.py crossdecode $F/page_letter.jpg $F/page_dense.jpg $F/page_codes.jpg \
  --vision-dir $S/vis_mixed --ref $S/refdump/bf16
```

`OVIS_MODEL_DIR` overrides the model directory (default: the LM Studio store,
opened read-only); `OVIS_REF_DIR` overrides the dump directory.

## 6. Next

Each step must keep token identity against mlx-vlm on the synthetic pages
(`cargo test --release`) and the repeat-page check in `ovis-read`; any
kernel change must keep the batch-invariance rules of section 3.1.

1. **Resolution** (decision reserved for the orchestrator): the largest
   lever by far (sections 2.4 and 3.3). Needs a check on real scans.
2. **Continuous batching.** A wave of decode rows currently runs until its
   longest page stops; refilling a finished row with the next page's prefill
   removes the idle rows. Gain depends on the spread of page lengths.
3. **Decode products.** Each simdgroup re-reads the batch rows' activations
   for every 4 outputs; computing 8 outputs per simdgroup (or staging the
   activations while keeping enough threadgroups) should cut the per-row
   cost at 8-16 rows. Decode attention reads the f16 KV cache at about
   150 GB/s; wider loads should roughly double that.
4. **Prefill GEMM.** 64x64 tiles reach about 6.8 TFLOP/s; larger tiles
   (128x64) or a better pipelined loader could save about 0.3 s per page at
   card resolution.
5. **Vision encoder.** At parity with MLX's fused attention; the remaining
   ideas (rope_split fused into the qkv GEMM, LayerNorm into the GEMM
   prologue) are worth 5-10% of the vision phase.
6. **Memory.** KV slots are sized for `max_tokens` (default 16384, the
   card's): 16 rows x (8083 + 16385) positions x 12 KiB = 4.8 GB. Passing a
   realistic per-page limit (2048 tokens covers 900 words) cuts this to
   about 2 GB.

Python (`ref/ovis_ref.py`) is debt: the engine no longer needs it to run.
It remains only to regenerate the reference dumps and the mlx-vlm baseline;
delete it once the dumps are frozen as golden files.
