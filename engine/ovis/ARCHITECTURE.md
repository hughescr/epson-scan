# OvisOCR2 engine: architecture, baseline, plan

Standalone Rust + Metal inference engine for OvisOCR2 on Apple silicon, built
for one use: whole-page OCR of 300 dpi colour scans (about 2545x3328), the
fixed documented prompt, thinking disabled, greedy decoding, many pages per
call, throughput over latency, deterministic output. Not part of the root
crate. Licence GPL-3.0-or-later (`LICENSE`): the Metal compute wrapper in
`src/sys.rs` is adapted from erisinky (https://github.com/Eriskii/erisinky,
GPL-3.0-or-later). `scand` runs the engine as a separate process over a pipe
(`ovis-serve`) and links none of its code. Other credits are in the
repository's `NOTICE`.

Status: the whole pipeline runs on Metal with no Python: JPEG/PNG in, page
text out (`Engine::read_pages`, binary `ovis-read`). Preprocessing, vision
encoder, embedding, text prefill and batched greedy decode match mlx-vlm
(section 3.2): greedy tokens are identical to mlx-vlm's on every synthetic
page tested, for decode batches of 1, 2, 3 and 8, and the detokenised text is
byte-identical. A page's text does not depend on the other pages in its job.
Speed and remaining work: sections 3.3, 4 and 6.

## 1. What the model is

The checkpoint (`sahilchachra/ovisocr2-int8-mlx` at the revision pinned in
the repository's `models.json`,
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
| `src/sys.rs` | The only `unsafe` module: mmap of the safetensors file, Metal device/queue/library, zero-copy no-copy buffer over the mapping, CPU buffer reads and writes (a write to a buffer over a read-only mapping panics), pipeline cache, command buffers with GPU timestamps, dispatch helper, profiling hooks (`OVIS_PROFILE`, section 3.6). Every `unsafe` block has a `// SAFETY:` comment. Structure follows erisinky's Metal wrapper (credited in the file). |
| `src/profile.rs` | Profiling records and reports (command-buffer timeline, per-dispatch GPU spans, per-phase and per-class tables, CSV trace). Safe code; the same module as engine/paddle's. |
| `src/weights.rs` | safetensors header parser and tensor table over the mmapped file (no copies); dtype/shape checks. |
| `src/config.rs` | `config.json`; rejects any architecture other than the one implemented. |
| `src/preprocess.rs` | JPEG decode, `smart_resize`, Pillow-exact bicubic resize (fixed point), normalise, patchify in merge-block order, position-table interpolation, 2D RoPE angles. CPU, one thread per page. |
| `src/prompt.rs` | Fixed prompt ids and MRoPE positions for a grid. |
| `src/vision.rs` + `src/kernels/vision.metal` | ViT + merger + token embedding on Metal for a batch of pages sharing one grid. |
| `src/text.rs` + `src/kernels/text.metal` | Text decoder: batched prefill (int8 GEMM, DeltaNet scan, causal flash attention) writing per-page decode slots (KV cache, DeltaNet and conv state), and the batched greedy decode loop; speculative verify rounds with groups of state banks (section 3.7). |
| `src/spec.rs`, `tests/spec_rounds.rs` | Where verify rounds' proposals come from: live (`ReadOptions::live`, drafted while pages decode) or replayed (file format, `ReadOptions::spec`); the verify-round exactness tests (section 3.7). |
| `src/fault.rs` | Faults the crate's own tests inject into live proposals (tokenizer, allocation, hint indexing, drafter panics) on their own thread; a constant "none" in any other build (section 3.7). |
| `../lookup-draft` (crate `lookup-draft`, GPL-3.0-or-later) | The drafter and the model's tokenizer (encode): `live::Page`, the drafter "combined c=4 m=2 no-markup" over one page's hint and its own output; the same code `tools/panel`'s simulator runs (section 3.7). |
| `src/tokenizer.rs` | Byte-level BPE detokeniser from `tokenizer.json`, and the model card's post-processing (strip, image-tag filter, truncated-repeat clean-up; ported from the card, Apache-2.0). |
| `src/pipeline.rs` | `Engine::read_pages`: pages ordered by grid, continuous batching over `decode_rows` rows cut to the KV budget, rows of any grids (vision and prefill in chunks of one grid as rows free up), CPU preprocessing overlapped with GPU work, per-page errors, per-phase timings. `src/repeat.rs`: the runaway guard. |
| `src/score.rs` | Word errors against ground truth (`ref/fixtures/*.txt`) after removing Markdown/HTML layout. |
| `src/refdump.rs`, `tests/parity.rs`, `tests/text_parity.rs`, `tests/detok.rs` | Reference-dump reader and the parity tests (vision, text, detokeniser). |
| `src/bin/ovis-read.rs` | Images to text with per-phase timings (min / median / max over runs), a digest of all output tokens per run, the repeat-page determinism check, optional reference and ground-truth comparison, and the profile report when `OVIS_PROFILE` is set; `--spec-live [--hints DIR]` decodes in verify rounds with live proposals, `--spec-drafts FILE` with replayed ones (section 3.7). |
| `src/serve.rs`, `src/bin/ovis-serve.rs`, `tests/serve_protocol.rs`, `tests/serve_gpu.rs` | The server protocol (frames, limits, request validation, reply builders, model hash, GPU-free request loop), the long-lived server binary that wires the loop to a loaded `Engine`, and its tests: the protocol over in-memory frames with a fake handler, and one end-to-end test that spawns the binary (section 3.5). |
| `src/bin/ovis-wer.rs` | Word errors of any text file (for example mlx-vlm output) against ground truth. |
| `src/bin/bench.rs` | Per-phase vision timings, per-op profiles of the vision block (`--profile`), text prefill layers and decode steps and ops at 1-16 rows (`--profile-text`), decode attention configurations at 1..=16 rows (`--attn-sweep`, `--context`), decode slots sized for a token limit (`--max-tokens`), optional dump of visual tokens, verify-round shaped decode steps (`--spec-a0`) and the cost of exact verify rounds' per-position DeltaNet dispatches (`--spec-a1`, section 3.7). |

Kernels: tiled GEMM with bias, residual and GELU epilogues (f32, and an
f16-operand variant with f32 accumulation reading bf16 weights directly:
`gemm_h`, 64x64x32 tiles in 10 KB of threadgroup memory, both tiles
row-major with 8-byte stores and the weight tile transposed on fragment
load, epilogue straight from the accumulator fragments);
LayerNorm; RoPE + head split; flash attention with scores, softmax and
accumulator in registers (structure after MLX's steel attention); quantised
embedding lookup with the visual-token scatter. `Precision::Mixed` (default)
uses f16 operands; `Precision::F32` is the reference-precision path.

Text kernels (`text.metal`):
- Prefill: `qgemm` (the layout of `gemm_h`; int8 weights dequantised to
  f16 in the tile loader, f32 accumulation; store, residual-add and SwiGLU
  epilogues on the fragments),
  `rmsnorm`, DeltaNet causal conv + gates (`gdn_conv`), the sequential packed
  delta-rule scan ported from mlx-vlm's packed Dk=128 Metal kernel
  (`mlx_vlm/models/qwen3_5/gated_delta.py`, which vendors it from mlx-lm;
  `gdn_scan`, f32 state),
  `gated_norm`, q/k norm + MRoPE + KV-cache write (`attn_prep`), causal flash
  attention for head dim 256 with the sigmoid-gate epilogue (`attn_prefill`).
  The DeltaNet layers use the sequential form, not the chunked form.
- Prefill encoding (`Text::prefill`): one serial compute encoder for the
  24 layers. The last layer (23) is the only row-reduced one, because only
  each page's last row is read by the final norm and lm_head. For that row
  alone it runs the Q projection, the o projection, the post-norm and the
  MLP. For every row it still runs the input norm, the K and V projections
  (K/V go to the cache) and the Q norm and RoPE, and attention dispatches
  one 32-query tile per head and page, of which one row is consumed. After
  prefill only the last row of each page holds the final hidden state; the
  full layer runs when a parity test captures its hidden states.
- Decode: int8 matrix-vector products batched over up to 8 rows per
  threadgroup with f32 dequantisation and accumulation (`qmv`, and
  `qmv_pair`, which issues two products of the same input, or gate+up with
  SwiGLU, as one dispatch), single-step conv/delta-rule kernels, split-K
  attention over 256-key chunks plus a combine kernel, and the lm_head fused
  with argmax (`qmv_argmax` + `argmax_reduce`; ties go to the lower id).
  The split attention has three kernels with the same bits: `attn_dec`
  (one key at a time) and `attn_dec_pipe2` / `attn_dec_pipe4` (the K/V of
  the next 2 or 4 keys loaded into registers before the current ones are
  used, the group's scores computed before its sequential online-softmax
  updates; each key's expressions and their order are those of
  `attn_dec`). Each writes per split a 258-float record (max, sum, 256
  outputs) whose vector part starts 2 floats in, stored through
  `packed_float4`. Each step picks a kernel from its working splits `S`
  (the sum over rows of `ceil((len + 1) / 256)`; `Text::attn_auto`):
  `pipe4` for `S <= 80`, `attn_dec` for `130 <= S <= 180` and
  `276 <= S <= 300`, `pipe2` otherwise. The rule was fitted for speed on
  this M3 Max with rows of equal length (section 3.4); a step of mixed
  lengths gets the kernel for its `S`, untested for speed. The GPU test
  `decode_attention_kernels_agree_bitwise` compares all three kernels and
  `Auto`'s choice, each at the live width, with `attn_dec` over the slot
  capacity, bit for bit (every split the combine reads, no write to the
  others, every combined output), on random K/V/Q in every attention layer:
  a step of 20 lengths around the split and pipeline-group edges, one of
  short rows only, one mixing 255, 256 and 257 keys, and one at each side
  of every edge of the rule (`S` = 80/81, 129/130, 180/181, 275/276,
  300/301), where `Auto` must pick the rule's kernel; every step's live
  width is below the 20 splits reserved.
- Decode loop (`Text::decode`): rows address their slot through a small
  per-step table, so finished rows drop out (compaction) without moving
  state; buffers are allocated once; the next token never leaves the GPU;
  two command buffers are in flight, so a stop is seen one step late and the
  extra step is discarded. The table also carries each row's own cache
  length and MRoPE position, so rows of different prompt lengths (pages of
  different grids) decode in one batch. The slot capacity `cap` is the KV
  stride of a slot and of the attention's split buffer (`ceil(cap / 256)`
  splits per row and head); the attention dispatch is
  `ceil((max_len + 1) / 256)` splits wide per row and KV head (the live
  width), `max_len` the step's longest cache before the step, and the
  threadgroups past a shorter row's own splits return at once, writing
  nothing. The combine reads only a row's own splits, so neither
  the capacity nor the other rows change any token.
- Token checks: the prefill tokens and every token read back are checked
  against the vocabulary (argmax over non-finite logits gives the sentinel
  `i32::MAX`); an invalid one fails the call. Step n + 1 is committed
  before step n's tokens are read back, so it may embed an invalid id;
  `embed_rows` clamps the id into the table (valid ids are unchanged), and
  `decode` waits for that step before returning the error, so no
  out-of-bounds read happens and no command buffer outlives the call. No
  step is committed after an invalid token is seen.
- Job (`Engine::read_pages_timed`, `src/pipeline.rs`): pages are queued
  grid by grid (grids in order of first appearance, input order within a
  grid) and decoded with continuous batching. Every slot of the job has
  one capacity, `cap` = longest prompt + largest token limit + 1, and the
  job gets `rows` = `decode_rows()` slots: at most `decode_rows` and the
  page count, and as many as fit `kv_budget` at `rows x cap x 12 KiB` (K
  and V, f16, 6 attention layers x 2 KV heads x 256); at least one, even
  if one slot alone is over the budget. The default budget is 5 GiB,
  enough for 16 rows of the largest grid (2880^2, prompt 8083) at the
  card's 16384-token limit (16 x 24468 x 12 KiB = 4.48 GiB);
  `ovis-serve --kv-budget-mib` and `ovis-read --kv-budget-mib` set it.
  Pages are encoded in chunks of at most `batch` consecutive pages of one
  grid (vision encoder, embedding, prefill into free slots; prefill writes
  only the chunk's slots) whenever enough slots are free for the next
  chunk; otherwise the `Decoder` (`src/text.rs`) decodes all rows until
  enough of them have finished, hands those back and frees their slots.
  So a finished page's row takes the next page while the other rows carry
  on, and a request of more pages than rows keeps its rows full until the
  queue is empty. A `Decoder::run` ends with no step in flight; the next
  one starts from each row's last token, written by the CPU, so a row's
  positions and tokens are those of an uninterrupted decode. A reused slot
  is fully rewritten by prefill (K/V of every prompt position, DeltaNet
  state from zero, conv window), and decode reads only positions it has
  written. One allocation of slots and decode buffers serves the job:
  KV for `rows x cap`, recurrent state (20 MB per row: DeltaNet 18.9 MB,
  conv 1.3 MB), attention splits for `cap`. Allocations return errors
  instead of panicking: a failed decode allocation fails the job's pages,
  a failed vision or prefill allocation fails its grid's. Vision and
  prefill buffers exist for one grid at a time, one set per grid sized
  for that grid's largest chunk in the job and reused for its smaller
  chunks (made when its first chunk starts, freed before the next grid's
  are made). Every kernel's extent and offset follow the chunk's page
  count, not the buffer's, and the GEMMs load rows past M as zero, so the
  larger buffer gives the same results. The CPU preparation of the next
  chunk runs on a worker thread while the GPU encodes and decodes.
  Failures: an encoding step that fails (vision, embedding or prefill
  command buffer, or its buffers) fails its chunk's pages and every page
  of its grid still queued, and no further CPU preparation is started for
  that grid (one already started is joined and dropped); an invalid
  prefill token fails its chunk's pages; a decode failure, or an invalid
  decode token, fails the pages decoding at that moment, and the queued
  pages carry on in the freed slots. An image that does not decode fails
  alone. `Timings::cpu_prep` counts every chunk encoded, `prep_wait` the
  time spent waiting for them.
- Runaway guard (`src/repeat.rs`, `ReadOptions::repeat_span`, default
  2048): a row whose last 2048 tokens repeat one unit of at most 200
  tokens is ended without a stop token, so the page is read as not
  stopped (the server's `truncated`), as it is when it reaches its token
  limit. The test is exact on token ids and incremental (a match count per
  period, updated per token). See "Runaway pages" in section 3.4.

**Batch invariance.** Every kernel computes a row's values with the same
operations in the same order whatever the other rows are: matrix-vector
products keep one FMA chain per (row, output); the prefill GEMMs accumulate
each output in 8-wide fragment steps in ascending k whatever the row's tile
or the row count; attention splits are fixed 256-key chunks, not a function
of batch size; the argmax tie-break is fixed.
So a page's tokens do not depend on batch size, position in the job, or the
prefill batch. Tested: identical tokens at decode batch 1, 2, 3 and 8
(`tests/text_parity.rs`); identical texts for repeats of a page at every
position of a 7-page job with prefill batch 2 and 4 decode rows (`ovis-read`);
in a job of crops with four different grids at 1024^2 (three crops share
one; plus an item that is not an image), each page's tokens equal those it
gets read alone, with a row per page (decode steps = the longest page's),
with prefill chunks of 2 and 3 rows, with chunks of 2 and 2 rows (pages
join rows of other grids as rows free up; a chunk of 1 runs on buffers
sized for 2), with a KV budget that leaves one row (decode steps = the sum
of the pages'), and with one that fits two rows (`tests/text_parity.rs`,
`mixed_grid_job_matches_pages_read_alone`). The row count under a budget
and the failure scopes are unit-tested without the GPU (`src/pipeline.rs`).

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
section 3.6 (engine phases split by the kernel-level profile); engine
phases are GPU seconds from command-buffer timestamps,
mlx-vlm phases are wall seconds around `mx.eval`. The F32 column and the
engine CPU rows come from an earlier measurement on a shared GPU.

| phase | engine Mixed | engine F32 | mlx-vlm (same page) |
|---|---|---|---|
| load (mmap, no copy) | 0.05 s | 0.05 s | 0.77 s |
| JPEG decode (CPU) | 0.012 | 0.014 | 0.013 |
| resize + patchify (CPU) | 0.107 | 0.116 | 0.128 (preprocess) |
| patch embed | 0.051 | 0.052 | in vision |
| 12 ViT blocks | 3.96 | 15.2 | in vision |
| merger | 0.018 | 0.28 | in vision |
| **vision total** | **4.03** | 15.6 | **3.83** |
| token embedding + scatter | 0.0002 | 0.0002 | 0.014 |

Per ViT block (Mixed, one page): attention 0.287 s (87%), fc1 + GELU 0.0138,
fc2 0.0131, qkv 0.0100, proj 0.0034, RoPE + split 0.0012, LayerNorm x2 0.001.
MLX's fused attention on the same shape, cool GPU: 0.268 s (11.6 TFLOP/s,
bf16 and f16 alike). The engine's attention runs at 10.8 TFLOP/s, its
f16-operand GEMMs at 10.9-11.4. The whole 0.20 s vision gap to mlx-vlm is
the attention (12 x 0.019 = 0.23 s); GEMMs, patch embedding and merger
together are faster than mlx-vlm's.

Three pages in one batch: 5.6 s per page for the blocks (attention 0.37 s
per page per block). Batching does not help the vision encoder: it is
compute bound and attention is per page.

Before/after for the kernels changed in this work (same page, GPU s per
block, min of runs):

| change | before | after |
|---|---|---|
| f16-operand GEMM (vs f32 simdgroup GEMM) | qkv 0.159, fc1 0.193, fc2 0.197 | 0.015, 0.022, 0.020 |
| f16-operand GEMM: f32 output tile staged in 16 KB of threadgroup memory (26 KB per threadgroup) and weight tile written transposed with scalar stores -> epilogue on the fragments, weight tile row-major with 8-byte stores, transposed on fragment load (10 KB); bit-identical outputs | qkv 0.0151, fc1 0.0208, fc2 0.0198, proj 0.0057 (6.6-7.6 TFLOP/s) | 0.0100, 0.0138, 0.0131, 0.0034 (10.9-11.4 TFLOP/s) |
| attention: threadgroup-staged softmax (f32) -> register softmax, unrolled, f16, 64 queries per threadgroup | 0.618 | 0.306 |
| step that mattered most: full unrolling of fragment loops | 0.913 (not unrolled) | 0.320 (unrolled) |
| 12 ViT blocks, one page | 14.74 | 3.96 |

Tried on the same GEMMs and not kept: prefetching the next k tile into
registers during the fragment products (9-15% slower: register pressure);
filling the weight fragments lane by lane instead of a transposed
`simdgroup_load` (0.7% faster, within run-to-run spread).

### 3.4 End-to-end timings (engine vs mlx-vlm)

Seconds per page on a cool GPU: every configuration ran after 150 s idle
(sustained load slows this GPU by 5-50%, section 3.6), one discarded
warm-up, then min over the runs; the GPU showed 0% utilisation before each.
mlx-vlm (`ovis_ref.py bench`, one page per call, so its per-page time is
the same for any job size) runs the letter page (332 output tokens), 12
runs at card resolution in two rounds, 6 runs at 2048^2. Engine 1-page
job: letter (333 tokens), 5 runs. Engine 8-page
job: the 6 synthetic pages plus letter and dense again (3670 tokens, mean
459 per page; 8 decode rows, 765 steps), 5 runs. Engine phases are
command-buffer GPU time, mlx-vlm phases are wall time around `mx.eval`;
"total" is wall time of the whole job divided by pages.

| max_pixels | system | CPU prep | vision | prefill | decode | total s/page |
|---|---|---|---|---|---|---|
| 8294400 (2880^2, card) | mlx-vlm, letter | 0.14 | **3.83** | **1.38** | **1.64** (202 tok/s) | **7.05** |
| 8294400 | engine, 1-page job (letter) | 0.12 | 4.03 | 1.16 | 1.84 (181 tok/s) | 7.23 |
| 8294400 | engine, 8-page job | 0.12 (0.015 not overlapped) | 4.08 | 1.18 | 0.78 | **6.11** |
| 4194304 (2048^2) | mlx-vlm, letter | 0.11 | **1.12** | **0.67** | **1.58** | **3.49** |
| 4194304 | engine, 1-page job (letter) | 0.09 | 1.17 | 0.54 | 1.81 | 3.64 |
| 4194304 | engine, 8-page job | 0.09 (0.011 not overlapped) | 1.17 | 0.54 | 0.71 | **2.46** |

The engine rows were measured in one cool-GPU session with the code at
1ed191c (before the GEMM and layer-23 changes of section 3.6) run
alongside: total s/page there 7.94 / 6.80 (card, 1 / 8 pages) and
3.98 / 2.81 (2048^2), vision 4.29-4.30 and 1.30, prefill 1.65-1.66 and
0.75-0.76, the same tokens.

What this shows:
- **Vision** is 5% slower than mlx-vlm at card resolution (4.03 vs
  3.83 s) and 4% at 2048^2. All of it is the ViT attention (0.287 vs
  0.268 s per block, 0.23 s per page); the GEMMs and the rest are faster
  than mlx-vlm's (section 3.3).
- **Prefill** is 16% faster at card resolution (1.16 vs 1.38 s) and 19%
  at 2048^2 (0.54 vs 0.67 s): int8 GEMMs at 10.6 TFLOP/s and layer 23
  for the last row only (section 3.6).
- **Decode**, one row alone, is 10-12% slower (1.81-1.84 vs 1.64 s for
  about 332 tokens). Batching is where the engine gains: 0.71-0.78 s per
  page in an 8-page job, against 1.6 s one page at a time for mlx-vlm.
- **End to end**, an 8-page job is 1.42x faster than mlx-vlm per page at
  2048^2 (2.46 vs 3.49 s) and 1.15x at card resolution (6.11 vs 7.05 s),
  where the vision encoder dominates. A 1-page job is 3-4% slower than
  mlx-vlm (7.23 vs 7.05 s, 3.64 vs 3.49 s).
- Resolution dominates everything else: card -> 2048^2 cuts the engine's
  8-page job from 6.11 to 2.46 s per page (section 2.4 for accuracy).

**Mixed grids.** The 8-page job of `ref/fixtures/mixed` (the 6 synthetic
pages cropped to their ink and scaled so their smallest print is 16 px,
plus letter and dense again; 6 distinct grids of 0.41 to 0.82 Mpx:
672x672, 608x1056, 896x672, 992x416, 1024x800, 832x512; 3670 tokens;
command in section 5), cool GPU, 1 warm-up + min of 5 runs, `ovis-read`,
seconds per page:

| code | vision | prefill | decode (GPU) | decode steps | total s/page |
|---|---|---|---|---|---|
| one decode per grid (7a1bf5f) | 0.060 | 0.094 | 1.817 | 2650 | 1.984 |
| one decode of the whole job, a row per page (default KV budget) | 0.060 | 0.094 | 0.652 | 765 | **0.816** |

Same tokens (digest `2588ca8fa280f80c` both; also with `--kv-budget-mib 1`,
one row). Padding the same pages to a common grid gave 1.01
s/page: more vision and prefill for the padding. The same-grid 8-page job
at 2048^2 is unchanged by mixed-grid decoding and the KV budget: 2.459 s/page
before, 2.467 after (one cool-GPU session, alternating; vision 1.166 both,
decode 0.714 vs 0.717; digest `d85d5881fa7642b4`).

Decode step before/after for the paired products (`bench --profile-text`,
interleaved runs, min of 5, GPU s per step at context 8083):

| rows | separate | paired |
|---|---|---|
| 1 | 0.00572 | 0.00548 |
| 2 | 0.00613 | 0.00588 |
| 4 | 0.00787 | 0.00736 |
| 8 | 0.01112 | 0.01032 |
| 16 | 0.01638 | 0.01664 |

**Decode attention** (`bench --attn-sweep --max-tokens 16384`: rows of
equal cached length, slots of `len + 16385` positions; each configuration
interleaved run by run, min of 5 runs, then the median of 3 sweeps; the GPU
below 60 C before each sweep, clock 1270-1380 MHz while it ran). "cap" is
the plain kernel dispatched over the slot capacity (`cap plain`); "auto"
is the engine's: the live width and `Text::attn_auto`'s kernel. In the
sweep every row of a step has the same length, so the rule was fitted on
equal-length rows only. Attention ms is one dispatch (20 back to back),
step ms the whole step:

| rows | context 4142: attention cap / auto | step cap / auto | context 8083: attention cap / auto | step cap / auto |
|---|---|---|---|---|
| 1 | 0.083 / 0.031 (-62%) | 5.39 / 4.89 (-9.1%) | 0.100 / 0.042 (-58%) | 5.28 / 4.81 (-8.9%) |
| 2 | 0.101 / 0.044 (-57%) | 5.83 / 5.48 (-6.0%) | 0.129 / 0.076 (-41%) | 5.79 / 5.60 (-3.2%) |
| 4 | 0.128 / 0.076 (-41%) | 6.61 / 6.37 (-3.7%) | 0.188 / 0.178 (-6%) | 7.08 / 6.97 (-1.6%) |
| 8 | 0.190 / 0.190 (0%) | 9.11 / 9.11 (0%) | 0.394 / 0.354 (-10%) | 10.52 / 10.19 (-3.1%) |
| 10 | 0.311 / 0.227 (-27%) | 11.18 / 10.50 (-6.0%) | 0.551 / 0.468 (-15%) | 12.73 / 12.07 (-5.2%) |
| 16 | 0.399 / 0.361 (-10%) | 14.13 / 13.85 (-2.0%) | 0.813 / 0.718 (-12%) | 16.82 / 16.11 (-4.2%) |

The rule was fitted at contexts 1100, 4142, 8083 and 12000 and checked at
2500, 6000 and 10000 (all 16 row counts each): auto's attention is at most
about 3% above the fastest of the three kernels, and at 4142, 6000 and
8083 never measurably above cap (worst +0.8%, within run-to-run spread;
the narrow plain band at 276-300 splits avoids a 1-2% loss of `pipe2`
there). At one row and context 8083 the pipelined kernel reads K/V at
about 395 GB/s (cap: 166 GB/s); at 16 rows about 370 GB/s (cap: 326). The
deeper pipeline holds more registers: at 3 or more rows of a long context
`pipe4` alone is up to 60% slower than cap, which is why the kernel is
chosen per step. The dispatch width alone (the plain kernel at the live
width instead of the slot capacity, 32 of 96 splits at context 8083 in
24468-position slots) changes attention by under 1% at most row counts;
where the capacity's extra threadgroups tip the GPU's scheduling it saves
up to 27% (context 4142 at 10 rows: 0.311 -> 0.227 ms, step -6%) and 2-3%
at a few others. In a whole job the width is within the clock noise: 16
synthetic pages at 2048^2, 16 rows, 1193 steps, plain kernel,
`--max-tokens` 16384 vs 4096 (slots of 20527 vs 8239 positions): best of
3 runs 10.70 / 10.91 ms per step at the capacity width, 10.66 / 11.19 at
the live width, the same tokens in all 12 runs (digest
`4061523269ad3be2`); per-run GPU clock means ranged 910-1282 MHz and
decode time follows it. On the 362 synthetic pages of `scand`'s tests
(`ovis-read --max-pixels 4194304`, all pages in one job), every page's
tokens are identical to those of the plain kernel over the slot capacity
(digest `1154b073ea554b32`).

Whole decode step, the plain kernel over the slot capacity ("cap",
measured on a build that dispatches only that way) vs the engine
("auto"), `bench --profile-text --max-tokens 16384` on the letter page:
context 8083, slots of 24468 positions; paired products; min of 5 runs,
median of 3 interleaved repeats, GPU clock 1350-1370 MHz, ms:

| rows | step cap | step auto | attention cap | attention auto |
|---|---|---|---|---|
| 1 | 5.41 | 4.89 (-9.6%) | 0.098 | 0.043 |
| 2 | 5.83 | 5.78 (-0.9%) | 0.129 | 0.076 |
| 4 | 7.16 | 6.93 (-3.2%) | 0.186 | 0.176 |
| 8 | 10.47 | 10.23 (-2.3%) | 0.387 | 0.347 |
| 16 | 16.84 | 16.08 (-4.5%) | 0.791 | 0.707 |

**Runaway pages.** On the 362-page synthetic set of `scand`'s tests
(2048^2, engine read of every page alone, guard off), 12 pages never emit a
stop token and decode to the 16384-token limit, repeating one line or table
row; their reply is `truncated` either way. Among the 350 pages that stop,
the longest exactly periodic tail is 850 tokens (period 170, a page that
repeats one paragraph); every other page stays at or below 95. The guard
(`src/repeat.rs`: 2048 tokens of one unit of at most 200) therefore never
touches a page that stops, and ends every runaway within 3200 tokens. The
7 runaway pages stored without an EXIF rotation, read as one 8-row job
(`ovis-read --rows 8`):
decode 181.5 -> 25.2 s GPU, the job 193.9 -> 37.5 s; every page still
`stopped false`, and each page's tokens are a prefix of its unguarded
tokens (2242-2958 of 16384). Without the guard one runaway holds its row
for 16384 steps: about 90 s of decode once it runs alone (5.5 ms per
step).

**`scand` jobs** (continuous batching and 64-page requests; 40 pages of the
synthetic set, `scand --reader engine:ovis --reader engine:paddle`, 3 runs
each, load average 1.1-2.7 with the GPU idle before each run): the Ovis
requests drop from 6 (8, 8, 8, 8, 7, 1 pages) to 2 (39, 1 pages), decode
steps from 6599 to 2985, Ovis decode from 47.6 to 31.3 s GPU (median),
Ovis total from 114.7 to 98.3 s; the same 28054 tokens and the same
readings, byte for byte. With 8-page requests continuous batching alone
changes nothing (6599 steps): each request already decodes as one row set.

### 3.5 Server protocol (`src/serve.rs`, `src/bin/ovis-serve.rs`)

`ovis-serve [--model-dir DIR] [--kv-budget-mib N] [--no-spec]` (defaults
`default_model_dir()` and 5120 MiB, the engine's `kv_budget`) loads the
engine once and then answers batch requests from its parent on stdin/stdout
until stdin closes. Without `--no-spec` the tokenizer of live proposals
loads beside the model (`Engine::load_with_tokenizer`). `--no-spec` leaves
`spec` out of the hello (so a client sends neither it nor hints) and
decodes every request plain, also one that asks for speculative decoding
anyway (its `spec` and `hint_text` are accepted). Anything else on the command line (an
unknown or repeated flag, a missing value, a budget that is not a whole
number from 1) prints the usage to stderr and exits 2. The parent never
links the engine (licence boundary): this protocol is the whole contract.
Version 1.

- **Frame.** 4 bytes unsigned big-endian `length`, then a UTF-8 JSON object
  of `length` bytes. A request frame is followed by a payload: the page
  images back to back in item order, each exactly its item's `len` bytes.
  Replies have no payload. Every frame written is flushed.
- **Limits** (constants in `serve`): header 1 MiB (length 0 or above is a
  framing error), 256 items per request, 64 MiB per item, 1 GiB payload per
  request. An item buffer is allocated only after its length passed the limits.
- **Hello** (first frame, once, after the model loaded):
  `{"type":"hello","protocol":1,"engine":"ovis","model":{"dir":"<canonical dir>","hash":"fnv1a64:<16 hex>"},"limits":{"max_items":256,"max_item_bytes":67108864,"max_request_bytes":1073741824},"options":["spec"]}`.
  `options` lists the optional request options the server offers: `spec`
  (and with it the items' `hint_text`); `[]` with `--no-spec`.
  If the model cannot be loaded the server writes
  `{"type":"error","id":null,"kind":"load","message":"..."}` instead and exits 1.
- **Model hash.** FNV-1a 64 (basis `0xcbf29ce484222325`, prime
  `0x100000001b3`) over every byte of `<dir>/config.json`, then the first
  `8 + N` bytes of `<dir>/model.safetensors` (N: the little-endian u64 in its
  first 8 bytes; N > 100 MiB is an error), written `fnv1a64:` + 16 lowercase
  hex digits. Computed from the files, not the loaded structures, so the
  parent can compute the same value without loading the model.
- **Request.** `{"type":"read","id":17,"items":[{"id":0,"len":912345,"hint_text":"..."},{"id":1,"len":899999}],"options":{"max_pixels":4194304,"spec":true}}`.
  `id`: u64 chosen by the parent. `items`: 1..=256 entries, each `id` a u64
  unique within the request and each `len` a u64 in 1..=64 MiB; an item
  may carry `hint_text`, a string of at most 32 KiB of UTF-8
  (`serve::MAX_HINT_BYTES`): the page's text from another reader, which
  speculative decoding drafts from (absent: the page's own output only).
  `options` is optional (`null` is not accepted); its keys are `max_pixels`,
  an integer in 200704..=16777216, which becomes `ReadOptions::max_pixels`
  (absent: the engine default, 2880^2), and `spec`, a boolean (absent:
  false): true decodes the request in verify rounds with live proposals
  (`ReadOptions::live`, section 3.7; same text). An unknown key is a bad
  request. Items are JPEG or PNG bytes. A request without `spec` and
  `hint_text` is read exactly as before them.
- **Per-item image limits.** Checked from each item's header before its
  pixels are decoded and before the prompt or any GPU buffer is sized from
  it (section 1.1): no side above 40,000 px, at most 250,000,000 pixels,
  aspect ratio at most 200:1, and a resized grid within `max_pixels`. An
  item outside them, or one that does not decode, gets an `image` error with
  the reason in `detail`; the other items of the request are read as usual.
- **One library call per request.** The handler owns the request and reads
  the pages in place from it (no copy). The server calls
  `Engine::read_pages_timed` once with all the pages of the request and
  `ReadOptions { max_pixels, kv_budget, live, ..ReadOptions::default() }` (16
  decode rows, the runaway guard on; `live`, with the items' hints, only
  for a request that asks for `spec` to a server without `--no-spec`),
  never per page, so the engine keeps
  its decode rows full across the whole request, whatever the pages' grids
  (section 3.1, "Job"). `scand` sends up to 64 pages a request.
- **Engine panic.** A panic in live proposals' drafting never gets here:
  the engine catches it where a hint is indexed and where a drafter
  proposes or commits, and that page decodes on without it (section 3.7).
  `serve::serve` catches a panic of the handler call. It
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
  ids, an item `len` of 0, bad or unknown `options`, a `hint_text` that is
  not a string or is longer than 32 KiB) is answered and the server
  continues with the next frame.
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
- **stderr.** `ovis-serve: model loaded in 0.12 s`; per request, a line of
  phase timings (`ovis-serve: timings: 8 pages, 8 rows, 1342 steps, 5674
  tokens; prep 0.700 (wait 0.090), vision 9.080, embed 0.000, prefill 4.300,
  decode 9.500 gpu / 9.510 wall, detok 0.002, total 23.100 s`: counts and
  seconds of `Timings`), with `OVIS_PROFILE` set a profile line
  (`ovis-serve: profile: 787 command buffers; total less phase walls
  0.1121 s of 11.5214; decode: wall 4.4670, gpu 4.4657, idle after commit
  0.0010; prefill: wall 2.2340, gpu 2.1771, idle after commit 0.0554;
  vision: wall 4.7083, gpu 4.6772, idle after commit 0.0228`: the
  request's total less the sum of its phase walls (a phase wall is a run
  of consecutive command buffers of one phase, first creation to last wait
  return, summed over its runs), and per phase its wall, GPU busy time and
  GPU idle after commit (idle time before a buffer that started on an idle
  GPU, counted from its commit; the request's first buffer and buffers
  queued behind another add none), after a request decoded in live verify
  rounds a line of their counts (`ovis-serve: spec: 2 pages, 2 with a
  hint; 428 rounds, 0 plain steps; 519 page-rounds, 1384 proposed, 893
  accepted, 2.721 tokens per page-round`: a page-round is one page's
  strip in a round and emits its accepted tokens plus one; `; 1 drafters
  dropped` follows when a drafter panicked), and then the request's line
  (`ovis-serve: request 17: 32 items, 31 ok, 1 failed, 88.10 s`, with
  `, engine panicked, exiting` appended after a panic) and one per error
  (`ovis-serve: error framing`). A panic hook prints only
  `ovis-serve: internal error at FILE:LINE`, never the payload.
- **Privacy.** No files are created; images and hints exist only in
  memory, in the frames and the engine. Neither recognised text, hint text
  nor image bytes ever reach stderr or the logs (an item's, the live
  options' and every `lookup_draft` type's `Debug` forms show only lengths
  and counts).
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
  crash. All servers are killed and reaped when `scand` ends. Only an
  `engine:ovis` reader with `ovis_spec` sends `spec` and `hint_text`, and
  only to a server whose hello lists `spec` (an older server, or one
  started with `--no-spec`, gets the plain request, and once the reader has
  seen such a hello `scand` makes no more hints for it); each hint is cut
  to 32 KiB at a character boundary when it is made, taken out of its page's
  cell (released) when the request is built, and hints that would make the
  header longer than 1 MiB are left out, from the last item back.

Tests: `tests/serve_protocol.rs` runs the loop with an in-memory reader and
writer and a fake handler (framing, limits, bad requests followed by a valid
one, malformed `spec` and `hint_text` among them, id mapping, one handler
call per request with the item bytes moved in, hints of any UTF-8 up to the
bound reaching the handler as sent beside an older client's request, no
hint text in the log lines, a panicking handler: reply with `exiting`,
nothing more read, status 3, model hash); `tests/serve_gpu.rs` spawns the
binary with only `HOME`, `TMPDIR` and `USER` in its environment
(`env_clear`; Metal needs nothing more), sends two batches (`max_pixels`
2048^2), the first with an item declaring 50000 x 50000 and a 201:1 strip
that must fail alone as `image` errors, and checks each text against the
in-process library call for the same pages and options; then the first
batch again with `spec` and hints (its own text, another, empty, control
characters) must get the same reply, with one `spec:` line and no hint text
on stderr; a server started with `--no-spec` lists no options in its hello
and reads a `spec` request plain.
It fails without the model unless `ENGINE_SKIP_GPU_TESTS=1`, which prints
`SKIPPED:` and passes.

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
| vision, 2880^2 | 4.033 | 4.033 | 4.037 | 4.028 |
| prefill, 2880^2 | 1.156 | 1.156 | 1.148 | 1.144 |
| decode, 2880^2 (333 steps, 1 row) | 1.838 | 1.818 | 2.255 | 1.922 |
| vision, 2048^2 | 1.167 | 1.168 | 1.166 | 1.163 |
| prefill, 2048^2 | 0.541 | 0.541 | 0.540 | 0.538 |

Vision: none. Prefill is slightly faster at kernel level because separate
passes let the independent projections (GDN qkv/z/b/a, attention q/k/v)
overlap, which the serial encoder forbids; a concurrent encoder that
allows it gained 0.004 s and was not kept (section 4, item 10). Decode
(unchanged code; one row's decode varies 1.74-1.84 s between sessions):
81,252 extra passes per page add about 6 us each; decode rows give
shares. Tokens are identical at every level
(digests `911dbcbe67e178da` one page, `d85d5881fa7642b4` 8 pages at
2048^2, `25c0eee7cf83368b` 8 pages at 2880^2).

**Thermal.** Under sustained compute load the GPU slows (engine/paddle
section 6: +5-10% after 60 s back to back, up to +50% without idle gaps).
In 8-page jobs at 2880^2 the 40 per-page ViT times (5 runs) range from
4.22 to 4.85 s with no pattern by position in the job, and one whole run
stayed flat at 4.27 s; at 2048^2 one run drifted from 1.275 to 1.382 s
while others stayed at 1.275. With idle gaps an 8-page job costs about
the same per page as a 1-page job (vision 4.08 vs 4.03 s at 2880^2,
1.167 vs 1.167 s at 2048^2). The slower vision that earlier measurements showed in
multi-page jobs on a hot GPU is this, not the code path and not the
overlapped CPU preprocessing (the last page of a job, with no
preprocessing beside it, is not faster).

**Vision, 2880^2** (N = 31824; GEMM FLOP = 2 x N x K x N_out x 12;
attention FLOP = 4 x N^2 x 64 x 12 heads x 12 blocks):

| class | calls/page | GPU s/page | share | FLOP/page | TFLOP/s |
|---|---|---|---|---|---|
| attention (`vit_attention_f16`) | 12 | 3.450 | 85.6% | 37.33 T | 10.8 |
| fc1 + GELU | 12 | 0.165 | 4.1% | 1.802 T | 10.9 |
| fc2 | 12 | 0.158 | 3.9% | 1.802 T | 11.4 |
| qkv | 12 | 0.120 | 3.0% | 1.352 T | 11.3 |
| proj | 12 | 0.041 | 1.0% | 0.451 T | 10.9 |
| patch embed + position (f32 GEMM) | 1 | 0.051 | 1.3% | 0.038 T | 0.7 |
| merger fc1 + GELU, fc2 | 2 | 0.018 | 0.4% | | |
| RoPE + head split | 12 | 0.015 | 0.4% | | |
| LayerNorm x 2, merger LayerNorm | 25 | 0.013 | 0.3% | | |
| **total** | 100 | **4.031** | | 43.0 T | 10.7 |

Before the GEMM change (same method, 1ed191c): fc1 0.249, fc2 0.237, qkv
0.181, proj 0.068 s (6.6-7.6 TFLOP/s), merger 0.026, total 4.285 s.

Attention is 0.287 s per block, 7% slower than MLX's fused attention on
this shape (0.268 s, cool GPU, section 3.3). Its memory traffic: each 64-query tile reads all of the head's K
and V, 48 x N^2 bytes per block, 583 GB per page from cache (169 GB/s);
compulsory DRAM traffic is about 2.9 GB per page. It is compute bound.
The GEMMs run at 10.9-11.4 TFLOP/s, level with engine/paddle's GEMM
(10.2-11.0). They used to run at 6.6-7.6: `gemm_h` (and `qgemm`) staged
the 64 x 64 f32 output tile in 16 KB of threadgroup memory (about 26 KB
per threadgroup in all, so about one threadgroup per core against about
three for 10 KB) and wrote the weight tile transposed with scalar half
stores. Both now keep the output in the accumulator fragments and write
both tiles row-major with 8-byte stores (10 KB per threadgroup); the
fragment products and their order are unchanged, and the outputs are
bit-identical to the old kernels' on every GEMM shape of a page (checked
on random inputs, residual and SwiGLU in place included).

2048^2 (N = 16060): attention 0.869 s (74.7%, 10.95 TFLOP/s), fc1 0.083,
fc2 0.081, qkv 0.060, proj 0.021 (10.8-11.4 TFLOP/s), patch embed 0.028,
merger 0.009, RoPE 0.007, LayerNorm 0.006; total 1.163 s (1.284 s before
the GEMM change).

**Prefill, 2880^2** (L = 8083 rows; GEMM FLOP = 2 x L x K x N_out x
layers, less Q, o_proj and the MLP of layer 23 for all but the last row;
attention FLOP = 4096 x L^2 x 5 layers, causal, plus layer 23's last
block; kernel level, so independent projections overlap):

| class | calls/page | GPU s/page | share | FLOP/page | TFLOP/s |
|---|---|---|---|---|---|
| MLP gate / up + SiLU x mul / down | 72 | 0.126 / 0.131 / 0.133 | 33.9% | 4.09 T | 10.5 |
| GDN in-projections qkv, z, b, a | 72 | 0.221 | 19.2% | 2.45 T | 11.1 |
| full attention (`attn_prefill`) | 6 | 0.220 | 19.1% | 1.34 T | 6.1 |
| GDN scan (sequential delta rule) | 18 | 0.145 | 12.6% | | |
| GDN out_proj | 18 | 0.059 | 5.2% | 0.61 T | 10.3 |
| attention q, k + v, o projections | 24 | 0.058 | 5.1% | 0.61 T | 10.5 |
| GDN causal conv | 18 | 0.024 | 2.1% | | |
| RMSNorm x 2, gated norm, q/k norm + RoPE + KV store, rest | 94 | 0.022 | 1.9% | | |
| **total** | 322 | **1.150** | | 9.10 T | 7.9 |

All prefill GEMMs: 0.729 s for 7.76 T, 10.6 TFLOP/s (before the GEMM
change: 1.169 s for 8.04 T, 6.9 TFLOP/s; total 1.608 s). Full attention
reads K/V from cache at about 197 GB/s. The last layer (23, full
attention) runs the Q projection, o projection, post-norm and MLP only for
each page's last row, the only row the final norm reads, and dispatches one
32-query attention tile of which one row is consumed; its input norm, K/V
projections and Q norm/RoPE still run for all rows (section 3.1):
unprofiled, 0.063 s less prefill per page
at 2880^2 (1.219 -> 1.156 s) and 0.021 s at 2048^2 (0.562 -> 0.541 s),
tokens unchanged.

2048^2 (L = 4142): MLP 0.201 s (10.4 TFLOP/s), GDN in-projections 0.117
(10.7), scan 0.074, attention 0.063 (5.6 TFLOP/s), GDN out 0.030,
attention projections 0.030, conv 0.012; total 0.539 s (0.752 s before
the GEMM and layer-23 changes).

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

| job | phase | command buffers | wall - GPU busy | of which GPU idle after commit |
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
in multi-page jobs), and the wait grows with the size of the KV buffers
it binds: with 4.5 GiB of KV bound, a 4-page job's prefill buffers waited
0.03-0.05 s longer per page than with the 0.94 GiB the job sizes for
itself. The vision buffers show the same delay only on first use in a
job. A 1-page job also spends about 0.1 s outside any command buffer
(buffer allocation, CPU position-table interpolation, slots). Uploads at
2880^2 are 98 MB of pixels per page plus a 98 MB position table per job:
204 MB and 0.011 s for a 1-page job.

**Per request in `ovis-serve`** (`OVIS_PROFILE=cb`, two back-to-back
requests of the same 4 synthetic pages at 2048^2 to one server, 4 rows,
3 runs, 1280-1380 MHz): 11.5-12.4 s per request; of the total less the
phase walls, 0.09 s is the first page's CPU preparation (not overlapped)
and 0.020-0.022 s the rest of the request's setup; GPU idle after commit
is 0.015-0.024 s for vision and 0.065-0.071 s for prefill.

### 3.7 Speculative-decoding verify rounds

In a verify round of lookup-drafted speculative decoding, each page feeds
its last token plus up to `k` proposed next tokens as extra rows ("a
strip") that share the page's KV slot at positions `len .. len + k`; the
outputs that agree with the proposals are kept, so one GPU step can emit
several tokens per page. The engine's verify rounds give exactly the
tokens of plain decode, whatever is proposed. They are off unless a job
asks for them: with proposals drafted live from a hint
(`ReadOptions::live`; an `ovis-serve` request with `options.spec`, which
`scand`'s `engine:ovis` sends by default, with each page's Vision text as
its hint), or replayed from a file (`ReadOptions::spec`, `ovis-read
--spec-drafts`).
With them off, decode issues the plain loop's dispatches. Two things exist
whether they are on or not: the three pipeline states they add
(`gdn_conv_bank`, `gdn_step_bank`, `slot_copy`) are compiled at start-up
with every other kernel, and the timing switch `OVIS_DECODE_ONE_DEEP=1`
below changes the plain loop's host scheduling on its own, with verify
rounds off.

**Step-shape costs** (timing only, built from the plain decode kernels).
Developer switches:

- `OVIS_DECODE_ONE_DEEP=1` (read when the model loads): the plain
  `Decoder` loop waits for each step's tokens before it commits the next
  (a verify loop must read every round back), whether verify rounds are on
  or off; it is separate from them and only for timing. The tokens are
  the same.
- `bench --spec-a0` (`Text::profile_step`): unprofiled single steps from
  explicit row tables. It runs independent rows (R = 1..16), strips
  (P = 1..4 pages, up to 16 rows, each page's rows on its own KV slot,
  the DeltaNet dispatches bound through a second row table to a scratch
  slot per row), and strips plus `k` one-row DeltaNet dispatch pairs per
  DeltaNet layer. The extra pairs stand in for the per-position dispatches
  of an exact strip built from the existing kernels.

Method: synthetic letter page, slots of prompt + 16385 positions (the
default token limit), 20 interleaved repetitions per configuration, 3
repeats, 15 s idle between runs, runs more than 15 % slower than the best
of their kind dropped. Values are the median GPU ms per step, measured
with the decode attention dispatched over the slot capacity with the plain
kernel (what `attn_cap_width` and `AttnKernel::Plain` give); they have
not been re-measured with the live width and the per-step kernel.

| | context 4142 (2048^2) | context 8083 (2880^2) |
|---|---|---|
| independent rows R = 1 / 2 / 4 / 8 / 9 / 16 | 5.71 / 6.20 / 7.29 / 9.65 / 10.72 / 14.72 | 5.75 / 6.30 / 7.53 / 10.91 / 12.07 / 17.75 |
| strip, 1 page, rows 1 / 2 / 4 / 5 / 9 | 5.69 / 5.95 / 6.87 / 7.63 / 9.95 | 5.79 / 6.31 / 7.32 / 7.92 / 11.01 |
| strip, 2 pages, rows 4 / 8 / 16 | 7.03 / 9.19 / 13.69 | 7.30 / 10.13 / 15.72 |
| one-row DeltaNet dispatch pairs, per draft token (fit) | 0.15 ms at 1 page, 0.21 at 2 | 0.19 at 1 page, 0.25 at 2 |

- **Strips and independent rows.** A strip costs 3-11 % less than the
  same number of independent rows. The saving grows with context and
  rows (8083, 2 pages x 8 rows: 15.72 against 17.75 ms), because the
  strip's rows read one page's K/V prefix and not R of them. The weight
  reads are the same, and the step to a ninth row costs a weight re-read
  in both (about +1.1 ms against 0.55-0.75 ms per row below it).
- **One-deep host gap.** Wall minus GPU time per step in the plain decode
  loop (`ovis-read`, 2048^2, 1 / 2 / 4 copies of one page) is 0.34-0.36 ms
  one deep against 0.002 ms two deep, whatever the page count.
- **Dispatches.** Each extra one-row dispatch costs about 4 us (36 per
  draft token at one page).
- **Heat.** The step times followed the GPU clock, not the temperature.
  The first four runs held 1350-1380 MHz under load (up to 99 C); after
  about four minutes of back-to-back runs, the clock settled at
  1145-1245 MHz on cooler runs, and the same configurations ran up to
  13 % slower. Configurations were interleaved within each run, so the
  ratios hold.

**Exact verify rounds.** Proposals come from one of two places
(`src/spec.rs`):

- **Live** (`ReadOptions::live`, `spec::Live`): each page's drafter
  (`lookup_draft::live::Page`, crate `engine/lookup-draft`) proposes up to
  k = 3 (`spec::LIVE_K`) tokens per round from the page's hint and its own
  output; rounds run while at most 4 pages (`spec::LIVE_MAX_PAGES`) decode
  together, plain steps while more do (below). The drafter is "combined
  c=4 m=2 no-markup": the last 4 normalised bytes of the output (HTML tags
  read as a space, whitespace runs as one space) looked up in the hint's
  index, the occurrence nearest after the cursor (two binary searches over
  the 4-byte gram's sorted positions, whatever the number of occurrences),
  its continuation (up to 128 bytes, cut back to a space) re-tokenized after
  the last 8 output tokens and taken from where the output's bytes end
  (none if no token boundary falls there); against that, the last 2 or more
  output tokens matched in the page's earlier output (the 256 most recent
  occurrences of the last token, matches up to 32 tokens), the tokens that
  followed; the longer match in bytes wins. After a round the hint cursor
  moves past the accepted tokens' bytes. Both indexes take in only the
  tokens added since the last round, in one pass over them, linear in their
  number (the first round after a long run of plain steps takes them all
  at once). A page without a hint drafts from its own output only. Bounds:
  a hint is cut to 32 KiB (`lookup_draft::live::MAX_HINT_BYTES`) at a
  character boundary and indexed once on the CPU preparation thread, in
  O(n log n) for n bytes: its normalised text (never longer than the hint)
  and one array of every 4-byte gram's end position sorted by gram
  (`lookup_draft::CharSource`; 4 bytes per byte of text), two allocations,
  at most 5 x 32 KiB = 160 KiB per page whatever the text; a page's
  own-output index and normalised text grow with its output (at most its
  token limit); the tokenizer's cache of pre-tokens is cleared past 16384
  entries. The tokenizer (`tokenizer.json`, encode) is loaded once per
  engine (`ovis-serve` loads it beside the model), at the latest before the
  first job that asks for live proposals is sized. The
  proposals are those of `panel draft`'s simulation of the same drafter for
  the same tokens and hint: both run `lookup_draft::State`, and `panel draft
  --dump-drafts` checks the engine's drafter round by round against its
  dump (0 of 111,701 round starts differ at k = 3 on the 362 synthetic
  pages with Vision's text as hints).
- **Replayed** (`ReadOptions::spec`, developer option): `panel draft
  --dump-drafts DIR` writes, for the same drafter at k = 2, 3, 4, the draft
  for every output position of every page (format in `src/spec.rs`), and
  `ovis-read --spec-drafts FILE --rows P` replays them while at most 16
  pages decode. A file's page token counts stop at the card's 16384-token
  limit, so no file can size a page's proposal table.

k is 1 to 4 (`spec::MAX_K`): the drafts file parser, both options,
`Slots::with_bank_groups` and the decoder each refuse more.

- **Round** (`Text::verify_round`, one synchronous command buffer): each
  page feeds its last token plus up to k proposals at positions
  `len .. len + w` of its own slot. Rows are position-major, widest strip
  first (`round_layout`): position j of every strip at least j + 1 wide is
  one contiguous block. Every kernel except the DeltaNet conv and state
  step runs unchanged once over all R rows. R is at most 16
  (`MAX_ROUND_ROWS`; `verify_round` refuses more): the decoder cuts the
  widest strips until a round fits min(16, decode rows).
- **Policy** (`Decoder::set_live`, `Decoder::set_spec`): while more pages
  are live than rounds take (4 live, 16 replayed), the decoder
  canonicalises them and runs plain two-deep steps until enough finish,
  then verify rounds; a decoder run that starts with more (pages join
  between runs as rows free up) goes back to plain steps. So a job's mode
  follows the pages decoding at each moment: a 16-row job runs plain
  steps until its last 4 pages, a job of 1 to 4 pages runs rounds
  throughout. The decode buffers hold max(rows, min(16, groups (k + 1)))
  rows. The DeltaNet conv and
  state step run once per position block on
  `gdn_conv_bank` / `gdn_step_bank`, line-for-line copies of the decode
  kernels that load the state from one index and store it to another.
  Attention runs unchanged: `attn_prep_dec` writes every row's K/V before
  the split attention reads keys `0 ..= len + j`. Its dispatch width and
  kernel come from every row of the round, each strip position counted at
  its own length `len + j` (`Text::round_keys`): the width is the live
  width of the longest row, `ceil((max(len + j) + 1) / 256)`, and the
  working splits `S` that pick the kernel sum `ceil((len + j + 1) / 256)`
  over all rows. Each row's threadgroups past its own splits return at
  once, as in a plain step. Taken from the strips' first rows instead, a
  strip whose later rows cross a multiple of 256 keys would leave their
  last split unwritten.
- **State banks** (`Slots::with_bank_groups`): groups of k pseudo-slots
  after the real ones (20.2 MB each, counted with the KV cache against
  `kv_budget`: rows are cut until both fit, and a live job whose banks do
  not fit at one row decodes plain), one group per page that can be in rounds at once:
  min(rows, 4) live, min(rows, 16) replayed, so a 16-row live job holds
  4 x 3 banks (242 MB). A page takes a free group when it enters rounds and
  gives it back when it is canonicalised (plain steps, or its slot handed
  back). Position 0 reads the row's selected bank and writes bank 0 (the
  slot's own state, whatever the group); position j reads bank j - 1 of
  the page's group and writes bank j. Two strips of one round on one
  group, or a group past the slots', are refused. A row's selector is 0
  when it is added (prefill writes bank 0); after a round that consumed m
  inputs it is m - 1. Selected banks are copied back to the slot
  (`slot_copy`, raw words) before any plain step and before a finished
  row's slot is handed back.
- **Fold** (`Decoder::set_spec`): each row's verified ids, in the original
  row order, one at a time through the token check, the stop and limit
  test and `Guard::push`, exactly as `step_until`; output j counts only if
  proposal j equals output j - 1. A proposal is cut to the tokens the row
  may still emit, so its KV writes stay inside `add`'s capacity check.
  Tokens, stop index and guard index are those of plain decode; a command
  error or invalid token fails the pages decoding in that round, as a
  plain step fails those in its step.
- **Failures of live proposals** (`Engine::run`, `Decoder::rounds`). They
  are an optimisation, so nothing that goes wrong in them fails or changes
  a page. The tokenizer loads before the job is sized; a tokenizer that
  does not load, state banks that do not fit `kv_budget` even at one row,
  or slots and decode buffers for them that cannot be allocated (freed
  before the retry) leave the job exactly plain: plain rows and buffers, no
  hint indexed, no round. A panic while a page's hint is indexed drops that
  hint (`catch_unwind` per page on the preparation thread). A panic in a
  drafter's `propose` or `commit` (`catch_unwind` in the decoder) drops
  that page's drafter and the tokenizer cache the drafters share, either of
  which may be half-updated; the page decodes on without proposals (rounds
  of one row for it, its plain tokens) and the others draft on with a new
  cache (`DecodeStats::dropped`, the `spec:` line's `drafters dropped`).
  Replayed proposals (developer option) keep their old sizing: one row at
  least, banks over budget or not, and an allocation error fails the job.

Tests (`tests/spec_rounds.rs`, GPU): per strip position, byte comparison
of argmax, residual stream, written DeltaNet state and conv window, and
reachable KV prefix against the same inputs fed one at a time by the
production decode step to a scratch copy of the page, for two pages
decoding together: full, partial and zero acceptance, two rejections in a
row, strips of 1 to 5 positions (up to 10 rows), KV past the logical
length and every attention split filled with NaN before every round, the
selected bank (checked to differ from bank 0) read by the next round,
canonicalisation then plain steps, and a slot reused by a new page while
its banks hold the old page's state. Strips of 5 cross positions
255/256/257 and 511/512/513 with the crossing page the longest of its
round (alone, or beside a shorter page), so attention sized from the
strips' first rows fails the comparison (a later row reads a NaN split);
every round's dispatch width and working splits are also checked against
all strip rows (`Text::round_attn`). Whole jobs (five
crops at 1024^2, 1 and 2 rows, finished pages' slots reused) with perfect,
wrong, mixed and no proposals at k = 2, 3, 4 give each page its plain
tokens, including stops inside a strip, per-page token limits inside a
strip and the runaway guard firing inside a strip. With perfect
proposals the test predicts each page's rounds from its length and
checks the round count (1 row) and the proposals computed past each
page's end (1 and 2 rows); it requires a page that stops on its stop
token strictly before its strip's last position, and in the guard case
a page that the guard ends short of its token limit. A job of 17 pages
at 17 rows gives plain tokens with plain steps first and then rounds of
at most 16 rows; a round of 17 rows, k above 4, more than 4 banks, two
strips on one group of banks, a group past the slots' groups and more
groups than slots are refused (the byte comparisons run each strip on a
group other than its slot's number). Whole jobs with live proposals
(five crops at 1024^2) give each page its plain tokens whatever the hints
hold: the page's own text, none, empty, another page's text, its own text
with every 7th character changed, another language, 37 KB of one character
(cut to the 32 KiB bound), control characters and tag soup; at 1, 2 and 4
rows (every step a round) and 5 (plain steps, then rounds), with stops,
token limits and the runaway guard inside strips. Jobs of 7 pages at 5
rows and 9 at 6 switch from plain steps to rounds and back as pages finish
and queued pages join. A GPU unit test (`pipeline::tests`, faults
injected on the test's thread by `src/fault.rs`, compiled only for tests)
gives three pages their plain tokens with no fault and with each failure:
the tokenizer, the allocation and a budget that holds one row but not its
banks (each then exactly plain: plain rows and steps, no round, no hint
indexed), a hint whose indexing panics (that hint dropped), and a drafter
that panics in `propose` or in `commit` (dropped; the other pages still
accept proposals). Unit tests cover the bounds and refuse a decode or teacher row
table with two rows of one slot, recurrent copies that write a state
twice or write one another pair reads, and profiling tables that write a
KV position or a recurrent state twice.

Corpus: the 362 synthetic pages at 2048^2 (`ovis-read --max-pixels
4194304`) with replayed proposals give token files identical to the plain
goldens on 362 of 362 pages (12 runaways included, the guard firing at the
same token), token digest `1154b073ea554b32` as plain, at k = 3 with 1
row and with 2 rows.

With live proposals (`ovis-read --spec-live --hints DIR --rows 4`, each
page's hint Vision's text as `panel draft --dump-hints` writes it) the
same pages give token files identical to the plain goldens on 362 of 362
pages, token digest `1154b073ea554b32`, with exactly the replayed run's
page-rounds and accepted tokens: the live drafter makes the dumped
proposals at every round start.

| corpus run (362 pages) | rounds | page-rounds | tokens per page-round | proposed / accepted | decode GPU / wall s |
|---|---|---|---|---|---|
| replayed, k = 3, P = 1 | 111,339 | 111,339 | 2.42 | 277,630 / 158,106 | 735.6 / 777.2 |
| replayed, k = 3, P = 2 | 55,760 | 111,339 | 2.42 | 277,630 / 158,106 | 483.3 / 505.0 |
| live, k = 3, 4 rows | 27,884 | 111,339 | 2.42 | 277,630 / 158,106 | 379.1 / 391.7 |

While every page's strip fits a round uncut (P (k + 1) <= 16, as here),
acceptance is a property of the proposals alone: the page-rounds and
accepted tokens do not depend on the row count. Past that the widest
strips are cut to fit 16 rows (k = 4 at P = 4: 20 rows cut to 16, width
4), so fewer tokens are accepted per page-round, and above 16 live pages
the decoder runs plain steps. The per-page-round rate matches the offline
simulation (2.38 on the headline pages).

Timing (25 pages: every 15th of the synthetic list, 2048^2, 15,474
output tokens; one job per run, unprofiled; per repeat and P the four
configurations back to back, order reversed on the second repeat, each
run started below 60 C GPU; 3 repeats). Decode speed-up is plain decode
time over verify-round decode time in the same repeat, median of 3
(range in brackets); ms are per output token after the first, median.

| P | plain wall ms/token | k = 2 wall | k = 3 wall | k = 4 wall | k = 2 / 3 / 4 GPU |
|---|---|---|---|---|---|
| 1 | 5.05 | 1.60x (1.60-1.63) | 1.73x (1.72-1.74) | 1.73x (1.73-1.76) | 1.70 / 1.83 / 1.82x |
| 2 | 2.87 | 1.46x (1.45-1.46) | 1.55x (1.55-1.55) | 1.47x (1.45-1.47) | 1.53 / 1.62 / 1.53x |
| 4 | 1.76 | 1.27x (1.26-1.27) | 1.28x (1.28-1.29) | 1.26x (1.25-1.27) | 1.31 / 1.32 / 1.30x |

- Tokens per page-round on these pages: 2.05 / 2.37 / 2.58 at k = 2 / 3
  / 4 (k = 4 at P = 4: 2.45, as 4 x 5 rows are cut to 16).
- Rows per round, k = 3: P = 1 mostly 4 (5,491 of 6,526 rounds; 1,014
  rounds of 1, no proposal); P = 2 mostly 8 (2,283) and 5 (856); P = 4
  mostly 16 (775), 13 (581) and 10 (165).
- Host time per round (wall minus GPU, one round in flight) is
  0.36-0.40 ms, about 5 % of wall at P = 1; plain decode keeps two steps
  in flight and shows none.
- The GPU clock while decoding was 1357-1379 MHz in every run (macmon,
  1 Hz; GPU 79-88 C under load).
- Target for the option: decode at least 1.3x at P = 1 and 1.1x at
  P = 2. Measured 1.60-1.76x and 1.45-1.55x.

Live, through `scand` (`scand process --reader engine:ovis`, its default
`--ovis-spec` against `--no-ovis-spec`; the same 25 pages as documents of
1 page (25) without `--duplex`, and of 2 (12), 4 (6) and 10 (2) with
`--duplex`, 2048^2; a run is every document of one size in one arm, the
two arms back to back, order reversed on the second repeat, each run
started below 60 C GPU, 3 repeats). Whole-run wall and the page requests'
decode wall (from the `timings` lines) are medians of 3; speed-ups are per
repeat (range).

| document | wall off / on s | speed-up | decode off / on s | decode speed-up | pages with a hint | tokens per page-round |
|---|---|---|---|---|---|---|
| 1 page | 171.7 / 136.2 | 1.20-1.28x | 78.2 / 45.4 | 1.68-1.74x | 25 of 25 | 2.36 |
| 2 pages | 123.3 / 103.2 | 1.19-1.20x | 53.9 / 33.4 | 1.61-1.62x | 24 of 24 | 2.37 |
| 4 pages | 94.9 / 83.9 | 1.13-1.14x | 36.7 / 25.0 | 1.47x | 24 of 24 | 2.37 |
| 10 pages | 63.0 / 59.2 | 1.05-1.07x | 19.4 / 16.1 | 1.19-1.21x | 20 of 20 | 2.62 |

- GPU clock: 1229-1292 MHz in every run of the 1-page row (a later
  session), 1368-1379 MHz in every run of the other rows. A single page
  has no other side, so a `--duplex` document of one page (the one side
  left of a sheet whose other side was dropped as blank) takes the 1-page
  row's path.
- A page handed to the engine before Vision answers (a file stored
  upright in a run without `--duplex`, or the one side left of a
  `--duplex` sheet) waits for its hint: `scand`
  starts the server while Vision reads, and builds each request once
  Vision has read its pages (or failed them). A side of a `--duplex` sheet
  is sent after Vision anyway (it waits for the bleed-through step) and
  does not wait at all. A page goes without a hint only when Vision did
  not read it or found no text on it, when the hints would push the
  request header past 1 MiB (left out from the last page back), when the
  wait reaches its last-resort timeout, or when the server does not offer
  `spec`.
- Where pages wait (same 25 pages and method, `--ovis-spec`, GPU clock
  1103-1351 MHz, medians of 3): from the job's start to its first request
  1.02 s for a single page, with or without `--duplex` (Vision's first
  pass over a synthetic page takes about 0.2 s and runs while the server
  starts), and 1.59 s for a document of 4 pages without `--duplex`, about
  0.5 s more; every page had its hint (75 of 75 single pages, 72 of 72
  pages in documents of 4), 2.36-2.37 tokens per page-round. Each 4-page
  document was read in one request of 4 pages.
- A 10-page document decodes 10 pages together in plain steps until 4 are
  left, then in rounds (892 page-rounds of its 12,477 tokens).
- Readings, `scand process` against `--no-ovis-spec`: identical on all
  362 synthetic pages in documents of 2 (`--duplex`, 361 of 362 pages with
  a hint, 2.43 tokens per page-round), and on every 5th page (73) in
  documents of 4 (`--duplex`, 72 with a hint, 2.44); the pages read as
  truncated (runaways) fail alike in both. On the 38 hard synthetic pages
  as documents of 1 (without `--duplex`) and of 2 (`--duplex`), every page
  read went with its hint (38 of 38 in both).

Per-position DeltaNet dispatches (`bench --spec-a1`, context 4142, median
of 20, against the same round with them merged into one dispatch per
layer by the bench-only `Text::profile_round_merged`, whose values are
wrong and which returns none): 0.14-0.31 ms, 2.5-4.1 % of a round at P = 1 (widths 2-5);
0.0-1.8 % at P = 2 and 4. Below 5 % of a round, so fused verify kernels
are not needed.

## 4. Ranked opportunities

Seconds are per 2545x3328 page on the M3 Max unless stated. "Measured" means
before/after on the same input; "expected" is an estimate from FLOPs or bytes
moved, not yet built.

| # | opportunity | status | gain per page | notes |
|---|---|---|---|---|
| 1 | Batched greedy decode (up to `decode_rows` rows within the KV budget, per-row stop, whatever their grids) | **built, measured** | decode per page: 1.74-1.81 s alone -> 0.78 s (card) / 0.72 s (2048^2) in an 8-page job; 8 pages of 6 different grids: 1.82 -> 0.65 s (section 3.4) | GPU s per step at context 8083, slots for 16384 tokens (section 3.4): 4.9 ms at 1 row, 6.9 ms at 4, 10.2 ms at 8, 16.1 ms at 16, i.e. 1.0 ms per row-token at 16 rows vs 4.9 ms alone. Attention over the KV cache grows with rows and context; the weight reads do not. |
| 2 | Input resolution | measured (engine and mlx-vlm) | card -> 2048^2: vision 4.03 -> 1.17 s, prefill 1.16 -> 0.54 s per page | Sections 2.4 and 3.4. Accuracy on the 6 synthetic pages was not worse at lower resolution. Reserved for the orchestrator; needs real scans. |
| 3 | Prefill with int8 dequantised to f16 in the GEMM tile loader; fragment epilogue; layer 23 for the last row only | **built, measured** | prefill 1.16 s per page vs mlx-vlm 1.38 s at card resolution, 0.54 vs 0.67 s at 2048^2 (cool GPU): 16-19% faster. The GEMM layout change alone: -0.43 s / -0.19 s per page; layer 23 last row: -0.063 / -0.021 s | All prefill GEMMs: 0.73 s for 7.8 TFLOP at 10.6 TFLOP/s; full attention 0.22 s, GDN scan 0.145 s (section 3.6). |
| 4 | Vision encoder | measured (engine and mlx-vlm, cool GPU) | 4.03 s vs mlx-vlm 3.83 s at card resolution (5% slower), 1.17 vs 1.12 s at 2048^2; the GEMM layout change gave -0.26 / -0.13 s per page | Attention 0.287 s/block vs MLX fused attention 0.268 s (0.23 s, the whole gap); GEMMs at 10.9-11.4 TFLOP/s. LayerNorm and RoPE together are 0.025 s per page, so fusing them into the GEMMs gains under 1%. Section 6, item 4. |
| 5 | Fused lm_head + argmax in decode | **built, measured** | lm_head + argmax 0.77 ms per step at 1 row, 1.04 ms at 8 | 254 MB of int8 weights per step at about 330 GB/s: close to the memory bandwidth. Returns one id per row. |
| 6 | Overlap CPU preprocessing with GPU work | **built, measured** | 0.12-0.16 s per page hidden | In an 8-page job only the first page's preparation (0.13 s) is not overlapped. |
| 7 | Paired decode products (qkv+z, b+a, k+v, gate+up with SwiGLU as one dispatch each) | **built, measured** | 4-7% per decode step at 1-8 rows; none measurable at 16 | Same results bit for bit (token parity re-run). Interleaved before/after in section 3.4. |
| 8 | Activations staged in threadgroup memory for decode products (8 simdgroups per threadgroup) | tried, reverted | about 2x slower | Too few threadgroups for N = 1024 outputs, plus barriers. |
| 9 | Shared-prefix prefill | not worth building | none | Only 4 tokens precede the image; the 123 prompt tokens come after it and depend on it. |
| 10 | Concurrent prefill encoder (independent projections overlap, barriers between steps) | tried, reverted | 0.004 s per page at 2880^2 and at 2048^2 (1.156 -> 1.152, 0.541 -> 0.537 s), within run-to-run spread; tokens unchanged | With the faster GEMMs little overlap is left to win: kernel level (separate passes, which overlap) gives 1.150 s against 1.156 serial. Not worth the barrier bookkeeping and the race risk. |
| 11 | Runaway guard (end a row whose last 2048 tokens repeat a unit of at most 200) | **built, measured** | 7 runaway pages: decode 181.5 -> 25.2 s; none of the 350 pages that stop is touched (section 3.4) | A runaway's reply is `truncated` with or without the guard. |
| 12 | Continuous batching: a finished row takes the next queued page, whatever its grid; `scand` sends up to 64 pages a request | **built, measured** | 40-page `scand` job: decode steps 6599 -> 2985, Ovis decode 47.6 -> 31.3 s, 0.41 s per page; same readings (section 3.4) | Vision and prefill still run in chunks of one grid (up to the free rows); the gain comes from never waiting on a request's longest page. |
| 13 | Decode attention dispatched over the step's longest row instead of the slot capacity | **built, measured** | under 1% at most row counts; up to 27% less attention (6% less step) where the capacity's empty threadgroups upset scheduling (context 4142, 10 rows); a 16-page job: within clock noise (section 3.4) | Same tokens. |
| 14 | Pipelined decode attention kernels (2 or 4 keys of K/V loaded ahead), chosen per step by the attention's work | **built, measured** | attention 41-62% less at 1-2 rows, 10-27% less at 10-16 rows, never measurably more; decode step 9% less at 1 row, 2-5% at 10-16 rows (section 3.4; equal-length rows) | Same bits as the plain kernel (GPU test). `pipe4` for every step is up to 60% slower at many rows. |

**int8 vs dequantise-to-f16.** For decode (bandwidth bound), keep int8: f16
weights would double the bytes per step (about 1.5 GB vs 0.8 GB). For prefill
(compute bound, 8083 rows per page), dequantising tiles to f16 inside the
GEMM loader costs no extra memory and lets the f16 simdgroup path run at the
measured 10.3-11.1 TFLOP/s; a one-time f16 copy of the text weights would cost
about 1.5 GB. The vision tower is already bf16 in the file; the engine runs
it with f16 operands and f32 accumulation (parity below).

**Generic-runtime features this use lets the engine drop.**
- Sampling, temperature, repetition penalties: greedy argmax only.
- Tokeniser encode and chat templating: the prompt is fixed ids (`src/prompt.rs`); only a detokeniser is needed.
- Variable image counts and sizes inside one sequence: one page per sequence; pages of one vision and prefill batch share a grid, so a request with mixed page shapes is encoded in chunks of one grid each and decoded together (`src/pipeline.rs`, `read_pages_timed`).
- Video and the temporal axis of the ViT: folded into the patch weights.
- Paged KV cache, prompt cache, MTP heads (absent in this file anyway), MoE. Speculative decoding is lookup-drafted only (no draft model), opt-in per request (section 3.7).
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

# Engine: tests (parity needs the dumps above; without them it is skipped), lints, bench
OVIS_REQUIRE_REF=1 cargo test --release -- --nocapture --test-threads 1
cargo clippy --release --all-targets && cargo fmt --check
./target/release/bench --runs 5 --profile ref/fixtures/page_letter.jpg
./target/release/bench --runs 5 --profile --pages 3 --dump-vision $S/vis_mixed $F/page_letter.jpg $F/page_dense.jpg $F/page_codes.jpg
./target/release/bench --runs 5 --profile-text ref/fixtures/page_letter.jpg   # prefill ops, decode steps per batch size
./target/release/bench --runs 5 --profile-text --max-tokens 16384 ref/fixtures/page_letter.jpg   # slots as a 16384-token job's
# Decode attention configurations at 1..=16 rows (section 3.4): before each run wait until the GPU is
# below 60 C (macmon pipe), log macmon beside it; repeat 3 times interleaved and take medians
for c in 1100 2500 4142 6000 8083 10000 12000; do
  ./target/release/bench --attn-sweep --context $c --runs 5 --max-tokens 16384 ref/fixtures/page_letter.jpg
done
# Verify-round shaped steps (section 3.7); 15 s idle between runs, 3 repeats each
for mp in 4194304 8294400; do
  ./target/release/bench --spec-a0 --max-pixels $mp --max-tokens 16384 --settle 10 --a0-out $S/a0-$mp.tsv $F/page_letter.jpg
done
for d in 0 1; do OVIS_DECODE_ONE_DEEP=$d ./target/release/ovis-read --raw --max-pixels 4194304 --pages 2 --warmup 1 --runs 2 $F/page_letter.jpg; done
# Exact verify rounds (section 3.7): proposals per position from panel draft, replayed;
# tokens must equal the plain run's (--out), whatever --rows
(cd ../../tools/panel && cargo run --release -- draft --pages PAGES.tsv --run SCANDRUN --tokens PLAIN_TOKENS_DIR \
  --tokenizer ~/.lmstudio/models/sahilchachra/ovisocr2-int8-mlx/tokenizer.json --dump-drafts $S/drafts)
./target/release/ovis-read --max-pixels 4194304 --warmup 0 --rows 2 --spec-drafts $S/drafts/drafts-k3.txt --out $S/spec IMAGE...
# Live verify rounds with the pages' hints (--dump-hints writes them; page text, private folder)
(cd ../../tools/panel && cargo run --release -- draft --pages PAGES.tsv --run SCANDRUN --tokens PLAIN_TOKENS_DIR \
  --tokenizer ~/.lmstudio/models/sahilchachra/ovisocr2-int8-mlx/tokenizer.json --dump-drafts $S/drafts --dump-hints $S/hints)
./target/release/ovis-read --max-pixels 4194304 --warmup 0 --rows 4 --spec-live --hints $S/hints --out $S/live IMAGE...
./target/release/bench --spec-a1 --max-pixels 4194304 --max-tokens 16384 --reps 20 --settle 10 $F/page_letter.jpg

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
# Mixed grids (section 3.4): ref/fixtures/mixed holds the 6 synthetic pages cropped
# to their ink and scaled so their smallest print is 16 px (committed PNGs; token
# digest 2588ca8fa280f80c). Add --kv-budget-mib N to see the rows a budget leaves.
C=$F/mixed
OVIS_PROFILE=0 ./target/release/ovis-read --raw --runs 5 --warmup 1 $C/page_letter.png $C/page_dense.png $C/page_codes.png \
  $C/page_small.png $C/page_table.png $C/page_ids.png $C/page_letter.png $C/page_dense.png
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

`OVIS_MODEL_DIR` overrides the model directory (default: scand's model
folder, `~/Library/Application Support/scand/models/ovis`, which
`./install.sh` provisions; opened read-only, each pinned file once, and
read and mapped from those descriptors; in scand's model folder each is
first checked against what the install verified, by scand's
`src/models/pin.rs` compiled in as `pin`, and a changed file is refused,
naming `./install.sh`); `OVIS_REF_DIR` overrides the dump directory (default:
`engine-ovis/refdump` in the system temporary directory, the `$S/refdump`
above). The reference dumps are not in the repository: they are made by the
`ref/ovis_ref.py dump ... --f32` line above, which needs the Python oracle and
the GPU. Without them, the tests that compare against them
(`tests/detok.rs`, `tests/parity.rs` and the two parity tests of
`tests/text_parity.rs`) print a `SKIPPED:` line naming the directory and pass;
`OVIS_REQUIRE_REF=1` turns that into a failure, for a run that must check
parity (any change to a kernel or to preprocessing).

## 6. Next

Each step must keep token identity against mlx-vlm on the synthetic pages
(`OVIS_REQUIRE_REF=1 cargo test --release`) and the repeat-page check in `ovis-read`; any
kernel change must keep the batch-invariance rules of section 3.1.

1. **Resolution** (decision reserved for the orchestrator): the largest
   lever by far (sections 2.4 and 3.3). Needs a check on real scans.
2. **Decode products.** Each simdgroup re-reads the batch rows' activations
   for every 4 outputs; computing 8 outputs per simdgroup (or staging the
   activations while keeping enough threadgroups) should cut the per-row
   cost at 8-16 rows. Decode attention reads the f16 KV cache at
   about 370-395 GB/s at context 8083 (section 3.4), near the memory
   bandwidth; little is left there.
3. **Vision attention and GEMMs** (tokens unchanged if each output keeps
   its order of accumulation). The whole remaining vision gap to mlx-vlm
   (0.20 s at 2880^2) is the ViT attention, 7% slower per block than
   MLX's fused kernel (0.23 s per page). `qgemm` and `gemm_h` run at
   10.3-11.4 TFLOP/s (section 3.6); an independent report gives 12-13.3
   TFLOP/s for a large half-precision GEMM on this chip (engine/paddle
   section 6), so larger tiles (64 x 128) might save about 0.11 s of
   prefill and 0.06 s of vision per page at 2880^2 (estimated). Prefetching
   the next k tile into registers was 9-15% slower (section 3.3).
4. **Prefill structure** (tokens unchanged): the 11-30 ms delay between
   commit and GPU start of every prefill command buffer grows with the size
   of the KV buffers it binds (section 3.6); KV sized to each job's real
   need (per-row slot offsets, item 5) should shrink it. Changes to
   numerics, each needing a parity decision: prefill attention runs at 6.1 TFLOP/s
   against 10.8 for the vision attention (about 0.09 s at 2880^2); the
   patch embedding is an f32 GEMM at 0.7 TFLOP/s (0.045 s; f16 operands);
   a chunked GDN scan in place of the sequential one (0.145 s; about 0.1 s
   to gain, estimated). Overlapping independent prefill projections was
   measured at 0.004 s and not kept (section 4, item 10).
5. **Memory.** The decode slots' KV cache is `rows x (longest prompt in
   the job + largest token limit in the job + 1) x 12 KiB`, kept within
   `kv_budget` (default 5 GiB; fewer rows when it does not fit, one row at
   least), plus 20 MB of DeltaNet and conv state per row (section 3.1,
   "Job"). At the card's 16384-token limit, 16 rows of 2880^2 (prompt
   8083) need 16 x 24468 x 12 KiB = 4.48 GiB. All slots share one
   capacity, so a short-prompt page in a job with a long one reserves the
   long one's: one 2880^2 page with fifteen 448^2 pages holds the same
   4.48 GiB. Per-row slot offsets would cut that to each row's own need
   (not built). Passing a realistic per-page limit (2048 tokens covers 900
   words) cuts 16 rows of 2880^2 to 16 x 10132 x 12 KiB = 1.86 GiB.

Python (`ref/ovis_ref.py`) is debt: the engine no longer needs it to run.
It remains only to regenerate the reference dumps and the mlx-vlm baseline;
delete it once the dumps are frozen as golden files.
