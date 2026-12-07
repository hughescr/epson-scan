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
| letter (332 tokens), cool GPU, min of 12 (section 3.4) | 0.013 | 0.128 | 3.83 | 0.014 | 1.38 (5843 tok/s) | 1.64 (202 tok/s) | 7.05 s |
| dense (686 tokens) | 0.017 | 0.132 | 4.70 | 0.018 | 1.63 | 3.49 (197 tok/s) | 10.1 s |
| codes (211 tokens) | 0.012 | 0.124 | 5.37 | 0.017 | 1.77 | 1.99 (106 tok/s, contended) | 10.1 s |

Stock `mlx_vlm.generate` on the same inputs: 7.6 s (letter), 9.1 s (dense),
9.4 s (codes) wall; peak memory 3.2 GB. Model load 0.87 s. The manual loop
peaks at 7.7 GB because it keeps the vision output alive for inspection.

Where the time goes (letter page): vision 54%, prefill 20%, decode 23%,
CPU preprocessing 2%.

MLX's fused attention alone on the ViT shape (12 heads x 31824 x 64, one
block) measured 0.268 s on a cool GPU (11.6 TFLOP/s, bf16 and f16 alike;
f32 0.377 s), and 0.35-0.54 s when contended.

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
| `src/sys.rs` | The only `unsafe` module: mmap of the safetensors file, Metal device/queue/library, zero-copy no-copy buffer over the mapping, pipeline cache, command buffers with GPU timestamps, dispatch helper, profiling hooks (`OVIS_PROFILE`, section 3.6). Every `unsafe` block has a `// SAFETY:` comment. Structure follows erisinky's Metal wrapper (credited in the file). |
| `src/profile.rs` | Profiling records and reports (command-buffer timeline, per-dispatch GPU spans, per-phase and per-class tables, CSV trace). Safe code; the same module as engine/paddle's. |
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
| `src/bin/ovis-read.rs` | Images to text with per-phase timings (min / median / max over runs), a digest of all output tokens per run, the repeat-page determinism check, optional reference and ground-truth comparison, and the profile report when `OVIS_PROFILE` is set. |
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

One 2545x3328 page (letter), card resolution. Engine Mixed and mlx-vlm:
cool GPU (150 s idle before each configuration), min of 5 and 12 runs,
section 3.6; engine phases are GPU seconds from command-buffer timestamps,
mlx-vlm phases are wall seconds around `mx.eval`. The F32 column and the
engine CPU rows come from an earlier measurement on a shared GPU.

| phase | engine Mixed | engine F32 | mlx-vlm (same page) |
|---|---|---|---|
| load (mmap, no copy) | 0.05 s | 0.05 s | 0.77 s |
| JPEG decode (CPU) | 0.012 | 0.014 | 0.013 |
| resize + patchify (CPU) | 0.107 | 0.116 | 0.128 (preprocess) |
| patch embed | 0.052 | 0.052 | in vision |
| 12 ViT blocks | 4.21 | 15.2 | in vision |
| merger | 0.026 | 0.28 | in vision |
| **vision total** | **4.26-4.29** | 15.6 | **3.83** |
| token embedding + scatter | 0.0002 | 0.0002 | 0.014 |

Per ViT block (Mixed, one page): attention 0.287 s (80%), fc1 + GELU 0.021,
fc2 0.020, qkv 0.015, proj 0.006, RoPE + split 0.0012, LayerNorm x2 0.001.
MLX's fused attention on the same shape, cool GPU: 0.268 s (11.6 TFLOP/s,
bf16 and f16 alike). The engine's attention runs at 10.8 TFLOP/s, its
f16-operand GEMMs at 6.6-7.6. Of the 0.45 s vision gap to mlx-vlm,
attention is 0.23 s (12 x 0.019) and the GEMMs, patch embedding and
merger the other 0.22 s.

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

Seconds per page on a cool GPU: every configuration ran after 150 s idle
(sustained load slows this GPU by 5-50%, section 3.6), one discarded
warm-up, then min over the runs; the GPU showed 0% utilisation before each.
mlx-vlm (`ovis_ref.py bench`, one page per call, so its per-page time is
the same for any job size) runs the letter page (332 output tokens), 12
runs at card resolution in two rounds interleaved with the engine, 6 runs
at 2048^2. Engine 1-page job: letter (333 tokens), 5 runs. Engine 8-page
job: the 6 synthetic pages plus letter and dense again (3670 tokens, mean
459 per page; one decode wave of 765 steps), 5 runs. Engine phases are
command-buffer GPU time, mlx-vlm phases are wall time around `mx.eval`;
"total" is wall time of the whole job divided by pages.

| max_pixels | system | CPU prep | vision | prefill | decode | total s/page |
|---|---|---|---|---|---|---|
| 8294400 (2880^2, card) | mlx-vlm, letter | 0.14 | **3.83** | **1.38** | **1.64** (202 tok/s) | **7.05** |
| 8294400 | engine, 1-page job (letter) | 0.12 | 4.26 | 1.67 | 1.74 (191 tok/s) | 7.90 |
| 8294400 | engine, same, interleaved with mlx-vlm | | 4.29 | 1.65 | 1.81 | |
| 8294400 | engine, 8-page job | 0.12 (0.015 not overlapped) | 4.31 | 1.66 | 0.78 | **6.82** |
| 4194304 (2048^2) | mlx-vlm, letter | 0.11 | **1.12** | **0.67** | **1.58** | **3.49** |
| 4194304 | engine, 1-page job (letter) | 0.09 | 1.30 | 0.76 | 1.81 | 4.00 |
| 4194304 | engine, 8-page job | 0.09 (0.011 not overlapped) | 1.30 | 0.76 | 0.72 | **2.82** |

What this shows:
- **Vision** is 12% slower than mlx-vlm at card resolution (4.29 vs
  3.83 s, interleaved) and 16% at 2048^2. At card resolution 0.23 s of
  the gap is the ViT attention (0.287 vs 0.268 s per block) and 0.22 s
  the GEMMs and the rest (section 3.3).
- **Prefill** is 19% slower at card resolution (1.65 vs 1.38 s) and 14%
  at 2048^2: the int8 GEMMs at 6.9 TFLOP/s (section 3.6).
- **Decode**, one row alone, is 6-14% slower (1.74-1.81 vs 1.64 s for
  about 332 tokens). Batching is where the engine gains: 0.72-0.78 s per
  page in an 8-page job, against 1.6 s one page at a time for mlx-vlm.
- **End to end**, an 8-page job is 1.24x faster than mlx-vlm per page at
  2048^2 (2.82 vs 3.49 s) and 1.03x at card resolution (6.82 vs 7.05 s),
  where the vision encoder dominates. A 1-page job is 12-15% slower than
  mlx-vlm.
- Resolution dominates everything else: card -> 2048^2 cuts the engine's
  8-page job from 6.8 to 2.8 s per page (section 2.4 for accuracy).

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

### 3.6 Per-kernel profile

**Method.** Apple GPUs sample counters only at stage (pass) boundaries:
on this M3 Max `supportsCounterSampling` is true for
`MTLCounterSamplingPointAtStageBoundary` and false for the dispatch, draw,
tile and blit points, and the only counter set is `timestamp`, so
per-dispatch timestamps inside one compute pass are not available through
the Metal 3 API (Metal 4's `MTL4ComputeCommandEncoder.writeTimestamp`
needs the MTL4 command model). `src/profile.rs` and the hooks in
`src/sys.rs` give two levels, read from `OVIS_PROFILE` when the model loads:

- `OVIS_PROFILE=cb`: the command-buffer timeline only (creation, commit,
  `GPUStartTime`/`GPUEndTime`, CPU blocked in waits, readback and upload
  time). Encoding is unchanged.
- `OVIS_PROFILE=1` (any value other than `cb`, `0`, `off`): also every
  dispatch, each in its own compute pass of the same command buffer with
  start and end timestamps in an `MTLCounterSampleBuffer`, resolved after
  the wait. Resolved values are nanoseconds of mach uptime, the clock of
  `GPUStartTime` (the first pass starts within 1 us of it).
- Unset, `0` or `off`: nothing is recorded; each hook is one branch on an
  `Option`. `OVIS_PROFILE_TRACE=FILE` writes the timeline as CSV.

`ovis-read` prints the report for the measured runs (warm-up excluded) and
a digest of all output tokens per run. Every dispatch carries a tag
`phase.class` (`e.tag(...)` in `vision.rs` and `text.rs`). Independent
passes can run concurrently, so the "GPU s" columns split overlapping time
evenly between the passes active at each instant; classes then add up to
the union of the phase's spans.

**Distortion** (letter page, min of 5 runs after a warm-up, each
configuration after 150 s idle; GPU seconds per page):

| phase | off | `cb` | kernel level | kernel level, union of spans |
|---|---|---|---|---|
| vision, 2880^2 | 4.264 | 4.296 | 4.290 | 4.281 |
| prefill, 2880^2 | 1.666 | 1.652 | 1.608 | 1.605 |
| decode, 2880^2 (333 steps, 1 row) | 1.741 | 1.843 | 2.225 | 1.898 |
| vision, 2048^2 | 1.298 | 1.297 | 1.287 | 1.284 |
| prefill, 2048^2 | 0.758 | 0.759 | 0.752 | 0.751 |

Vision: none. Prefill is faster at kernel level because separate passes
let the independent projections (GDN qkv/z/b/a, attention q/k/v) overlap,
which the serial encoder forbids: that 0.058 s at 2880^2 is a measured
gain on offer (section 4). Decode: 81,252 extra passes per page add about
6 us each; decode rows give shares. Tokens are identical at every level
(digests `911dbcbe67e178da` one page, `d85d5881fa7642b4` 8 pages at
2048^2, `25c0eee7cf83368b` 8 pages at 2880^2).

**Thermal.** Under sustained compute load the GPU slows (engine/paddle
section 6: +5-10% after 60 s back to back, up to +50% without idle gaps).
In 8-page jobs at 2880^2 the 40 per-page ViT times (5 runs) range from
4.22 to 4.85 s with no pattern by position in the job, and one whole run
stayed flat at 4.27 s; at 2048^2 one run drifted from 1.275 to 1.382 s
while others stayed at 1.275. With idle gaps an 8-page job costs the same
per page as a 1-page job (vision 4.309 vs 4.264 s at 2880^2, 1.2975 vs
1.2975 s at 2048^2). The slower vision that earlier measurements showed in
multi-page jobs on a hot GPU is this, not the code path and not the
overlapped CPU preprocessing (the last page of a job, with no
preprocessing beside it, is not faster).

**Vision, 2880^2** (N = 31824; GEMM FLOP = 2 x N x K x N_out x 12;
attention FLOP = 4 x N^2 x 64 x 12 heads x 12 blocks):

| class | calls/page | GPU s/page | share | FLOP/page | TFLOP/s |
|---|---|---|---|---|---|
| attention (`vit_attention_f16`) | 12 | 3.448 | 80.4% | 37.33 T | 10.8 |
| fc1 + GELU | 12 | 0.249 | 5.8% | 1.802 T | 7.2 |
| fc2 | 12 | 0.237 | 5.5% | 1.802 T | 7.6 |
| qkv | 12 | 0.181 | 4.2% | 1.352 T | 7.5 |
| proj | 12 | 0.068 | 1.6% | 0.451 T | 6.6 |
| patch embed + position (f32 GEMM) | 1 | 0.052 | 1.2% | 0.038 T | 0.7 |
| merger fc1 + GELU, fc2 | 2 | 0.026 | 0.6% | | |
| RoPE + head split | 12 | 0.015 | 0.3% | | |
| LayerNorm x 2, merger LayerNorm | 25 | 0.013 | 0.3% | | |
| **total** | 100 | **4.287** | | 43.0 T | 10.0 |

Attention is 0.287 s per block, 7% slower than MLX's fused attention on
this shape (0.268 s, cool GPU, section 3.3). Its memory traffic: each 64-query tile reads all of the head's K
and V, 48 x N^2 bytes per block, 583 GB per page from cache (169 GB/s);
compulsory DRAM traffic is about 2.9 GB per page. It is compute bound.
The GEMMs run at 6.6-7.6 TFLOP/s where engine/paddle's GEMM reaches
10.2-11.0 on similar shapes. `gemm_h` stages the 64 x 64 f32 output tile
in 16 KB of threadgroup memory (about 26 KB per threadgroup in all, so
about one threadgroup per core against about three for paddle's 10 KB),
writes the weight tile transposed with scalar half stores, and reads f32
activations; `qgemm` in `text.metal` has the same structure.

2048^2 (N = 16060): attention 0.868 s (67.6%, 10.95 TFLOP/s), fc1 0.121,
fc2 0.120, qkv 0.088, proj 0.034 (6.7-7.8 TFLOP/s), patch embed 0.027,
merger 0.013, RoPE 0.007, LayerNorm 0.006; total 1.284 s.

**Prefill, 2880^2** (L = 8083 rows; GEMM FLOP = 2 x L x K x N_out x
layers; attention FLOP = 4096 x L^2 x 6 layers, causal; kernel level, so
independent projections overlap):

| class | calls/page | GPU s/page | share | FLOP/page | TFLOP/s |
|---|---|---|---|---|---|
| MLP gate / up + SiLU x mul / down | 72 | 0.195 / 0.219 / 0.216 | 39.1% | 4.27 T | 6.8 |
| GDN in-projections qkv, z, b, a | 72 | 0.341 | 21.2% | 2.45 T | 7.2 |
| full attention (`attn_prefill`) | 6 | 0.254 | 15.8% | 1.61 T | 6.3 |
| GDN scan (sequential delta rule) | 18 | 0.145 | 9.0% | | |
| GDN out_proj | 18 | 0.094 | 5.8% | 0.61 T | 6.5 |
| attention q, k + v, o projections | 24 | 0.101 | 6.3% | 0.71 T | 7.0 |
| GDN causal conv | 18 | 0.023 | 1.5% | | |
| RMSNorm x 2, gated norm, q/k norm + RoPE + KV store, rest | 94 | 0.022 | 1.4% | | |
| **total** | 322 | **1.611** | | 9.65 T | 6.0 |

All prefill GEMMs: 1.166 s for 8.04 T, 6.9 TFLOP/s. Full attention
reads K/V from cache at about 197 GB/s. The last layer (23, full
attention) computes Q, attention, o_proj, post-norm and MLP for all 8083
rows although only the last row reaches the output (K/V of all rows are
needed for the cache): 0.079 s per page at 2880^2, 0.030 s at 2048^2 (one
sixth of the attention-layer costs plus one 24th of the MLP).

2048^2 (L = 4142): MLP 0.316 s (6.9 TFLOP/s), GDN in-projections 0.167,
scan 0.074, attention 0.071 (5.9 TFLOP/s), attention projections 0.051,
GDN out 0.046, conv 0.012; total 0.751 s.

**Decode** (shares; seconds = share x unprofiled GPU time):

| class | 1 page, 2880^2 (333 steps, 1 row) | 8 pages, 2048^2 (95.6 steps per page) | 8 pages, 2880^2 (95.6 steps per page) |
|---|---|---|---|
| MLP down | 15.6% | 17.2% | 16.1% |
| MLP gate + up + SiLU (paired) | 14.9% | 15.9% | 14.2% |
| final norm + lm_head + argmax | 13.7% | 11.8% | 11.1% |
| attention partial (256-key chunks) | 12.6% | 11.8% | 18.1% |
| GDN qkv + z (paired) | 11.8% | 10.8% | 10.2% |
| GDN out_proj | 8.3% | 8.4% | 7.7% |
| GDN b + a (paired, 16 outputs each) | 4.0% | 4.0% | 3.7% |
| GDN state step | 2.4% | 5.4% | 5.1% |
| RMSNorm x 2 | 5.0% | 4.1% | 3.8% |
| attention q, k + v, o | 6.4% | 6.5% | 6.1% |
| attention combine, prep; GDN conv, gated norm; embed | 5.5% | 4.2% | 4.5% |

One row: the products read about 0.8 GB per step and take 74.7% of
5.2 ms, about 204 GB/s effective. The b + a pair (2 x 16 x 1024 weights)
costing 4% shows the per-dispatch floor of tiny products (overstated at
kernel level).

**Outside the kernels** (`cb` level, seconds per page, median of 5 runs):

| job | phase | command buffers | wall - GPU busy | of which commit to GPU start |
|---|---|---|---|---|
| 1 page 2880^2 | vision | 3 | 0.023 | 0.018 |
| | prefill (embed + layers) | 2 | 0.017 | 0.017 |
| | decode | 333 (two in flight) | 0.002 | 0.002 |
| 1 page 2048^2 | vision / prefill / decode | 3 / 2 / 333 | 0.012 / 0.012 / 0.001 | 0.009 / 0.011 / 0.001 |
| 8 pages 2880^2 | vision / prefill / decode | 3 / 2 / 95.6 | 0.016 / 0.031 / 0.000 | 0.015 / 0.030 / 0.000 |
| 8 pages 2048^2 | vision / prefill / decode | 3 / 2 / 95.6 | 0.004 / 0.024 / 0.000 | 0.003 / 0.024 / 0.000 |

Decode keeps two command buffers in flight, so CPU encoding (0.027 s per
page) and token readback are hidden. Every page's prefill command buffer
waits 11-30 ms between commit and GPU start (more at the larger size and
in multi-page jobs); the cause is not identified
(the likely one is the first GPU touch of a fresh slot region in the
multi-GB decode-state buffers, which are sized for `max_tokens` 16384).
The vision buffers show the same delay only on first use in a job. A
1-page job also spends about 0.1 s outside any command buffer (buffer
allocation, CPU position-table interpolation, slots). Uploads at 2880^2
are 98 MB of pixels per page plus a 98 MB position table per job: 204 MB
and 0.011 s for a 1-page job.

## 4. Ranked opportunities

Seconds are per 2545x3328 page on the M3 Max unless stated. "Measured" means
before/after on the same input; "expected" is an estimate from FLOPs or bytes
moved, not yet built.

| # | opportunity | status | gain per page | notes |
|---|---|---|---|---|
| 1 | Batched greedy decode (all pages of a job in one decode loop, per-row stop) | **built, measured** | decode per page: 1.74-1.81 s alone -> 0.78 s (card) / 0.72 s (2048^2) in an 8-page job (section 3.4) | GPU s per step at context 8083 (shared GPU, min of runs): 5.2 ms at 1 row, 7.2 ms at 4, 10.5 ms at 8, 16.2 ms at 16, i.e. 1.0 ms per row-token at 16 rows vs 5.2 ms alone. Attention over the KV cache grows with rows and context; the weight reads do not. |
| 2 | Input resolution | measured (engine and mlx-vlm) | card -> 2048^2: vision 4.26 -> 1.30 s, prefill 1.67 -> 0.76 s per page | Sections 2.4 and 3.4. Accuracy on the 6 synthetic pages was not worse at lower resolution. Reserved for the orchestrator; needs real scans. |
| 3 | Prefill with int8 dequantised to f16 in the GEMM tile loader | **built, measured** | prefill 1.65 s per page vs mlx-vlm 1.38 s at card resolution, 0.76 vs 0.67 s at 2048^2 (cool GPU): 14-19% slower | All prefill GEMMs: 1.17 s for 8.0 TFLOP at 6.9 TFLOP/s; full attention 0.25 s, GDN scan 0.14 s (section 3.6). Gain needs a faster GEMM (section 6, item 4) and the prefill changes of item 5. |
| 4 | Vision encoder | measured (engine and mlx-vlm, cool GPU) | 4.29 s vs mlx-vlm 3.83 s at card resolution (12% slower), 1.30 vs 1.12 s at 2048^2 | Attention 0.287 s/block vs MLX fused attention 0.268 s (0.23 s of the gap); GEMMs at 6.6-7.6 TFLOP/s, patch embedding and merger (0.22 s). LayerNorm and RoPE together are 0.025 s per page, so fusing them into the GEMMs gains under 1%. Section 6, item 4. |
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

# Per-kernel profile (section 3.6): idle 150 s before each line (thermal);
# each prints min / median / max per phase, the token digest per run, and
# per-phase and per-class tables over the 5 measured runs
P8="$F/page_letter.jpg $F/page_dense.jpg $F/page_codes.jpg $F/page_small.jpg $F/page_table.jpg $F/page_ids.jpg $F/page_letter.jpg $F/page_dense.jpg"
for v in 0 cb 1; do
  for mp in 8294400 4194304; do
    OVIS_PROFILE=$v OVIS_PROFILE_TRACE=$S/prof_${v}_$mp.csv ./target/release/ovis-read --raw --runs 5 --warmup 1 --max-pixels $mp $F/page_letter.jpg
    OVIS_PROFILE=$v ./target/release/ovis-read --raw --runs 5 --warmup 1 --max-pixels $mp $P8
  done
done
# mlx-vlm against the engine on a cool GPU (section 3.4): idle 150 s before each line
$S/venv/bin/python -I ref/ovis_ref.py bench $F/page_letter.jpg --runs 6 --skip-stock --max-pixels 8294400 --out $S/mlx_cool.json
OVIS_PROFILE=0 ./target/release/ovis-read --raw --runs 5 --warmup 1 --max-pixels 8294400 $F/page_letter.jpg
# Metal System Trace (Instruments) of one page
xcrun xctrace record --template 'Metal System Trace' --output $S/ovis.trace \
  --launch -- ./target/release/ovis-read --raw $F/page_letter.jpg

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
4. **GEMMs, prefill and vision** (tokens unchanged if each output keeps its
   order of accumulation). `qgemm` and `gemm_h` run at 6.6-7.6 TFLOP/s
   (section 3.6) against 10.2-11.0 for engine/paddle's GEMM on similar
   shapes. Their 64 x 64 output tile is staged in 16 KB of f32 threadgroup
   memory, so about one threadgroup fits per core; the weight tile is
   written transposed with scalar half stores. Reaching 10 TFLOP/s saves
   about 0.36 s of prefill and 0.22 s of vision per page at 2880^2 (0.18
   and 0.11 s at 2048^2), about the 0.22 s of the vision gap to mlx-vlm
   that is not attention (section 3.3). The other 0.23 s is the ViT
   attention itself, 7% slower per block than MLX's fused kernel.
5. **Prefill structure** (tokens unchanged). In ranked order, seconds per
   page at 2880^2 / 2048^2: compute only the last row after layer 23's K/V
   store (Q, attention, o_proj, post-norm, MLP): 0.079 / 0.030; let the
   independent projections (GDN qkv, z, b, a; attention q, k, v) run
   concurrently, which the kernel-level profile measured: 0.058 / 0.006;
   find the 11-30 ms delay between commit and GPU start of every prefill
   command buffer; cut the 0.1 s of job setup outside command buffers.
   Changes to numerics, each needing a parity decision: prefill attention
   runs at 6.3 TFLOP/s against 10.8 for the vision attention (about
   0.09 s at 2880^2); the patch embedding is an f32 GEMM at 0.7 TFLOP/s
   (0.045 s; f16 operands); a chunked GDN scan in place of the sequential
   one (0.145 s; about 0.1 s to gain, estimated).
6. **Memory.** KV slots are sized for `max_tokens` (default 16384, the
   card's): 16 rows x (8083 + 16385) positions x 12 KiB = 4.8 GB. Passing a
   realistic per-page limit (2048 tokens covers 900 words) cuts this to
   about 2 GB.

Python (`ref/ovis_ref.py`) is debt: the engine no longer needs it to run.
It remains only to regenerate the reference dumps and the mlx-vlm baseline;
delete it once the dumps are frozen as golden files.
