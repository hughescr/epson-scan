# OvisOCR2 engine (`ovis-serve`)

Standalone Rust + Metal inference engine for OvisOCR2 on Apple silicon, built
for one call pattern: whole-page OCR of colour scans (a 300 dpi page is about
2545x3328), the model card's fixed prompt, thinking disabled, greedy decoding,
many pages per call, throughput over latency, deterministic output. It is not
part of the root crate (`engine/ovis` has its own workspace). Licence
GPL-3.0-or-later (`LICENSE`): the Metal compute wrapper in `src/sys.rs` is
adapted from erisinky (https://github.com/Eriskii/erisinky,
GPL-3.0-or-later). Other credits are in the repository's `NOTICE`.

The whole pipeline runs on Metal with no Python: JPEG or PNG in, page text out
(`Engine::read_pages`, binary `ovis-read`, server `ovis-serve`). A page's text
does not depend on the other pages in its job.

## 0. How scand uses it

`scand` never links this code. Its `engine:ovis` reader
(`src/reader/engine.rs`) starts `ovis-serve` as a child process in its own
process group, with only `HOME`, `TMPDIR` and `USER` in its environment, and
talks to it over stdin and stdout (section 3). The server loads the model
once and then answers batch requests until its stdin closes; it ends itself
within seconds when its client goes away, so it lives no longer than the
`scand worker` that started it. Models are loaded only during jobs: the
worker exits `idle_unload_seconds` (default 60) after the last job.

- **Page input.** Each page goes as a JPEG or PNG item, up to 64 pages in one
  request. The request's `max_pixels` option is scand's `ovis_max_pixels`
  (`--ovis-max-pixels`; default 4194304 = 2048^2, accepted 200704 to
  16777216): the engine scales a larger page down to a grid within it. The
  engine's own default, used when the option is absent, is 2880^2 (the model
  card's). With `ovis_compact` or `ovis_glyph_px`, scand reshapes each page
  itself (crop to its ink, scale to a print size) and sends it on exactly the
  grid the engine would resize it to. At 2048^2 a 2545x3328 page becomes a
  1760x2336 image (patch grid 146 x 110, 4015 image tokens, prompt 4142
  tokens).
- **Vision's text as a hint.** The engine reads the whole page image. With
  `ovis_spec` (default on, `--no-ovis-spec` turns it off) scand also puts the
  page's text from Apple Vision into the item as `hint_text`. The engine uses
  it only as a source for lookup drafting in speculative decoding (section
  4): proposals are checked against the model's own greedy choice, so the
  output is identical to a run without the hint, and only the speed changes.
  Recognised text never reaches the logs.
- **Memory.** `ovis-serve` peaks at 5.6 to 5.9 GB during a job (section 6).

## 1. The model

The checkpoint (`sahilchachra/ovisocr2-int8-mlx` at the revision pinned in the
repository's `models.json`; `config.json` `architectures =
Qwen3_5ForConditionalGeneration`) is a plain **Qwen3.5-0.8B** vision-language
model after OCR post-training. It has **no Ovis visual embedding table**: the
ViT + merger output rows are written directly into the token embeddings at the
`<|image_pad|>` positions. `model.safetensors` is about 1.0 GB. The engine
accepts only this architecture (`src/config.rs` rejects any configuration the
kernels were not written for).

- Vision tower: Qwen3-VL style ViT, 12 blocks, width 768. **bf16, not
  quantised** in this file.
- Text model: 24 layers, hidden 1024, hybrid: layers `3, 7, 11, 15, 19, 23`
  are full (softmax) attention, the other 18 are Gated DeltaNet (linear
  attention with a recurrent state). Weights are MLX 8-bit affine.
- Tied embeddings: `lm_head` = `embed_tokens` (quantised, vocab 248320).
- No multi-token-prediction tensors.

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
   itself would overshoot (a `max_pixels` just above `min_pixels`: the floor,
   or the `min_pixels` ceil on a thin strip, e.g. 169 x 1 at 448^2 becomes
   5824 x 64) the page is refused instead, so a grid never exceeds
   `max_pixels`. Unit tests sweep sizes around 200:1 against a port of the
   processor and check every accepted grid against `max_pixels` at the edges
   of the option range.
3. Resize with Pillow `BICUBIC` on uint8 (Pillow `Resample.c` fixed point,
   22-bit coefficients, horizontal pass then vertical, clip to 0..255).
4. `x/255`, then `(x - 0.5)/0.5` per channel.
5. Cut into 16x16 patches; temporal patch 2 duplicates the frame. The
   processor emits `[patches, 1536]` in `(C, T, H, W)` order, with patches in
   **merge-block order**: `(block_row, block_col, row_in_block, col_in_block)`
   for 2x2 merge blocks.

Resize limits: the model card uses `min_pixels = 448*448`,
`max_pixels = 2880*2880`. The bundled `preprocessor_config.json` defaults are
different (`65536 .. 16777216`). The engine uses the card's as its defaults
(`ReadOptions`); a request may lower or raise `max_pixels` within 200704 to
16777216.

| input | `max_pixels` | resized (h x w) | patch grid | patches | image tokens | prompt tokens |
|---|---|---|---|---|---|---|
| 2545x3328 page | 2880^2 (engine default) | 3264 x 2496 | 204 x 156 | 31824 | 7956 | 8083 |
| 2545x3328 page | 2048^2 (scand default) | 2336 x 1760 | 146 x 110 | 16060 | 4015 | 4142 |

The prompt is 4 prefix tokens + image tokens + 123 suffix tokens (the model
card's OCR instruction, `<|im_end|>`, the assistant header and the empty think
block `<think>\n\n</think>\n\n`). The ids are in `src/prompt.rs`.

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
The suffix continues at `4 + max(th, tw)`. Generation continues from there
(`src/prompt.rs`, `mrope_positions`).

**Stop.** `config.json` names `eos_token_id = 248044` (`<|endoftext|>`) but
the chat turn ends with `<|im_end|>` (248046). The engine stops on either.
The card's output limit is 16384 tokens (`ReadOptions::max_tokens`).

### 1.4 State sizes per page

- Full-attention KV cache: 6 layers x 2 KV heads x 256 x (K + V) x 2 bytes
  = 12 KiB per position at f16 (`KV_BYTES_PER_POSITION`).
- Gated DeltaNet state: 18 x 16 x 128 x 128 x 4 bytes = 18.9 MB (f32),
  independent of length; conv window 18 x 3 x 6144 x 4 bytes = 1.3 MB.

### 1.5 FLOPs per page (2880^2, N = 31824 patches, L = 8083)

| phase | FLOPs | notes |
|---|---|---|
| ViT attention | 37.3 T | `4 * N^2 * 64 * 12 heads * 12 blocks`; quadratic in patches |
| ViT linear | 5.4 T | qkv + proj + fc1 + fc2 |
| patch embed + merger | 0.24 T | |
| text prefill linear | 8.0 T | `2 * 497M non-embedding params * L` |
| text prefill attention | 1.6 T | 6 causal layers, 8 heads x 256 |
| decode | 1.5 G per token | weight-read bound: about 0.8 GB of int8 weights + KV per step |

The vision encoder is about 80% of all arithmetic per page, and its attention
is quadratic in the patch count: halving the pixel count cuts it by 4x. Input
resolution is therefore the largest lever on cost (section 7); scand's default
`ovis_max_pixels` is 2048^2, below the card's 2880^2.

## 2. The engine crate

### 2.1 Layout

| file | role |
|---|---|
| `src/sys.rs` | The only `unsafe` module: mmap of the safetensors file, Metal device/queue/library, zero-copy no-copy buffer over the mapping, CPU buffer reads and writes (a write to a buffer over a read-only mapping panics), pipeline cache, command buffers with GPU timestamps, dispatch helper, profiling hooks (section 8). Every `unsafe` block has a `// SAFETY:` comment. Structure follows erisinky's Metal wrapper (credited in the file). |
| `src/profile.rs` | Profiling records and reports (command-buffer timeline, per-dispatch GPU spans, per-phase and per-class tables, CSV trace). Safe code; the same module as engine/paddle's. |
| `src/weights.rs` | safetensors header parser and tensor table over the mmapped file (no copies); dtype/shape checks. |
| `src/config.rs` | `config.json`; rejects any architecture other than the one implemented. |
| module `pin` (scand's `src/models/pin.rs`, compiled in with `#[path]` in `src/lib.rs`) | The load-time check of scand's model folder against what `scand install` verified: each pinned file is opened once and read and mapped from that descriptor; in scand's model folder a changed file is refused. |
| `src/preprocess.rs` | JPEG/PNG decode, `smart_resize`, Pillow-exact bicubic resize (fixed point), normalise, patchify in merge-block order, position-table interpolation, 2D RoPE angles. CPU, one thread per page. |
| `src/prompt.rs` | Fixed prompt ids and MRoPE positions for a grid. |
| `src/vision.rs` + `src/kernels/vision.metal` | ViT + merger + token embedding on Metal for a batch of pages sharing one grid. |
| `src/text.rs` + `src/kernels/text.metal` | Text decoder: batched prefill (int8 GEMM, DeltaNet scan, causal flash attention) writing per-page decode slots (KV cache, DeltaNet and conv state), the batched greedy decode loop, and speculative verify rounds with groups of state banks (section 4). |
| `src/spec.rs` | Where verify rounds' proposals come from: live (`ReadOptions::live`, drafted while pages decode) or replayed (a drafts file, `ReadOptions::spec`, developer option). |
| `src/fault.rs` | Faults the crate's own tests inject into live proposals (tokenizer, allocation, hint indexing, drafter panics), on their own thread; a constant "none" in any other build. |
| `../lookup-draft` (crate `lookup-draft`, GPL-3.0-or-later) | The drafter and the model's tokenizer (encode): `live::Page`, the drafter "combined c=4 m=2 no-markup" over one page's hint and its own output. `tools/panel`'s simulator (`panel draft`) runs the same code. The BPE merge loop in `src/bpe.rs` is adapted from erisinky. |
| `src/tokenizer.rs` | Byte-level BPE detokeniser from `tokenizer.json`, and the model card's post-processing (strip, image-tag filter, truncated-repeat clean-up; ported from the card, Apache-2.0). |
| `src/pipeline.rs` | `Engine::read_pages`: pages ordered by grid, continuous batching over `decode_rows` rows cut to the KV budget, rows of any grids, CPU preprocessing overlapped with GPU work, per-page errors, per-phase timings. |
| `src/repeat.rs` | The runaway guard (section 2.5). |
| `src/serve.rs`, `src/bin/ovis-serve.rs` | The server protocol (frames, limits, request validation, reply builders, model hash, GPU-free request loop) and the long-lived server binary that wires the loop to a loaded `Engine` (section 3). |
| `src/score.rs`, `src/bin/ovis-wer.rs` | Word errors against ground truth (`ref/fixtures/*.txt`) after removing Markdown/HTML layout; `ovis-wer TRUTH.txt HYP... [--show SUBSTR]...` scores any text file. |
| `src/refdump.rs`, `tests/` | Reference-dump reader and the tests (section 5). |
| `src/bin/ovis-read.rs` | Images to text with per-phase timings (min / median / max over runs), a digest of all output tokens per run, the repeat-page determinism check, optional reference and ground-truth comparison, and the profile report when `OVIS_PROFILE` is set; `--spec-live [--hints DIR]` decodes in verify rounds with live proposals, `--spec-drafts FILE` with replayed ones. |
| `src/bin/bench.rs` | Per-phase vision timings, per-op profiles of the vision block (`--profile`), text prefill layers and decode steps and ops at 1-16 rows (`--profile-text`), decode attention configurations at 1..=16 rows (`--attn-sweep`, `--context`), decode slots sized for a token limit (`--max-tokens`), optional dump of visual tokens, verify-round shaped decode steps (`--spec-a0`) and the cost of exact verify rounds' per-position DeltaNet dispatches (`--spec-a1`). |

### 2.2 Kernels

`src/kernels/vision.metal` and `src/kernels/text.metal` are compiled together
at start-up (`KERNELS`; the text kernels use helpers of the vision file).
Activations are f32.

Vision kernels:
- Tiled GEMM with bias, residual and GELU epilogues: `gemm` (f32 operands) and `gemm_h`
  (f16 operands with f32 accumulation, reading bf16 weights directly): 64x64x32
  tiles in 10 KB of threadgroup memory, both tiles row-major with 8-byte
  stores and the weight tile transposed on fragment load, epilogue straight
  from the accumulator fragments. `Precision::Mixed` (default) uses f16
  operands; `Precision::F32` is the reference-precision path
  (`ovis-read --vision-f32`).
- `layernorm`; `vit_rope_split` (RoPE + head split).
- `vit_attention`: flash attention with scores, softmax and accumulator in
  registers (structure after MLX's steel attention), 32-key blocks, 64 queries
  per threadgroup on the f16 path, scores and accumulation in f32.
- `embed_tokens`: quantised embedding lookup with the visual-token scatter.

Text prefill kernels:
- `qgemm` (the layout of `gemm_h`; int8 weights dequantised to f16 in the tile
  loader, f32 accumulation; store, residual-add and SwiGLU epilogues on the
  fragments), `rmsnorm`, DeltaNet causal conv and gates (`gdn_conv`), the
  sequential packed delta-rule scan ported from mlx-vlm's packed Dk=128 Metal
  kernel (`mlx_vlm/models/qwen3_5/gated_delta.py`, which vendors it from
  mlx-lm; `gdn_scan`, f32 state), `gated_norm`, q/k norm + MRoPE + KV-cache
  write (`attn_prep`), causal flash attention for head dim 256 with the
  sigmoid-gate epilogue (`attn_prefill`). The DeltaNet layers use the
  sequential scan form.
- One serial compute encoder for the 24 layers (`Text::prefill`). Layer 23 is
  the only row-reduced one, because only each page's last row is read by the
  final norm and `lm_head`: for that row alone it runs the Q projection, the
  o projection, the post-norm and the MLP. For every row it still runs the
  input norm, the K and V projections (K/V go to the cache) and the Q norm and
  RoPE, and attention dispatches one 32-query tile per head and page, of which
  one row is consumed. After prefill only the last row of each page holds the
  final hidden state; the full layer runs when a parity test captures hidden
  states.

Text decode kernels:
- Int8 matrix-vector products batched over up to 8 rows per threadgroup with
  f32 dequantisation and accumulation (`qmv`; `qmv_pair` issues two products of
  the same input, or gate+up with SwiGLU, as one dispatch), single-step
  conv/delta-rule kernels, and the lm_head fused with argmax (`qmv_argmax` +
  `argmax_reduce`; ties go to the lower id, so each step returns one id per
  row).
- Split-K attention over 256-key chunks plus a combine kernel
  (`attn_dec_combine`). Three kernels give the same bits: `attn_dec` (one key
  at a time) and `attn_dec_pipe2` / `attn_dec_pipe4` (the K/V of the next 2 or
  4 keys loaded into registers before the current ones are used, the group's
  scores computed before its sequential online-softmax updates; each key's
  expressions and their order are those of `attn_dec`). Each writes per split
  a 258-float record (max, sum, 256 outputs) whose vector part starts 2 floats
  in, stored through `packed_float4`. Each step picks a kernel from its working
  splits `S` (the sum over rows of `ceil((len + 1) / 256)`; `Text::attn_auto`):
  `pipe4` for `S <= 80`, `attn_dec` for `130 <= S <= 180` and
  `276 <= S <= 300`, `pipe2` otherwise. The rule was fitted for speed with
  rows of equal length; a step of mixed lengths gets the kernel for its `S`.
  The GPU test `decode_attention_kernels_agree_bitwise` compares all three
  kernels and `Auto`'s choice, each at the live width, with `attn_dec` over the
  slot capacity, bit for bit, on random K/V/Q in every attention layer: steps
  with lengths around the split and pipeline-group edges, short rows only,
  rows of 255, 256 and 257 keys, and one step at each side of every edge of
  the rule (`S` = 80/81, 129/130, 180/181, 275/276, 300/301), where `Auto`
  must pick the rule's kernel.
- The kernels that verify rounds add (`gdn_conv_bank`, `gdn_step_bank`,
  `slot_copy`) are compiled with every other kernel (section 4).

**Decode loop** (`Text::decode`, `Decoder`). Rows address their slot through a
small per-step table, so finished rows drop out (compaction) without moving
state; buffers are allocated once; the next token never leaves the GPU; two
command buffers are in flight, so a stop is seen one step late and the extra
step is discarded. The table also carries each row's own cache length and
MRoPE position, so rows of different prompt lengths (pages of different
grids) decode in one batch. The slot capacity `cap` is the KV stride of a slot
and of the attention's split buffer (`ceil(cap / 256)` splits per row and
head); the attention dispatch is `ceil((max_len + 1) / 256)` splits wide per
row and KV head (the live width), `max_len` the step's longest cache before
the step, and the threadgroups past a shorter row's own splits return at
once, writing nothing. The combine reads only a row's own splits, so neither
the capacity nor the other rows change any token.

**Token checks.** The prefill tokens and every token read back are checked
against the vocabulary (argmax over non-finite logits gives the sentinel
`i32::MAX`); an invalid one fails the call. Step n + 1 is committed before
step n's tokens are read back, so it may embed an invalid id; `embed_rows`
clamps the id into the table (valid ids are unchanged), and `decode` waits for
that step before returning the error, so no out-of-bounds read happens and no
command buffer outlives the call. No step is committed after an invalid token
is seen.

### 2.3 A job (`Engine::read_pages_timed`, `src/pipeline.rs`)

1. **Order and limits.** Each page's grid comes from its header
   (`header_dims`, `Grid::checked`), before anything is decoded or allocated: a
   page over the size or aspect limits fails alone as `Image`. Pages are
   queued grid by grid (grids in order of first appearance, input order within
   a grid).
2. **Slots.** Every slot of the job has one capacity, `cap` = longest prompt +
   largest token limit + 1, and the job gets `rows` = `decode_rows()` slots:
   at most `ReadOptions::decode_rows` (default 16) and the page count, and as
   many as fit `kv_budget` at `rows x cap x 12 KiB`; at least one, even if one
   slot alone is over the budget. The default budget is 5 GiB, enough for 16
   rows of the largest grid (2880^2, prompt 8083) at the card's 16384-token
   limit (16 x 24468 x 12 KiB = 4.48 GiB). `ovis-serve --kv-budget-mib` and
   `ovis-read --kv-budget-mib` set it. One allocation of slots and decode
   buffers serves the job: KV for `rows x cap`, recurrent state (20 MB per row:
   DeltaNet 18.9 MB, conv 1.3 MB), attention splits for `cap`. Allocations
   return errors instead of panicking.
3. **Continuous batching.** Pages are encoded in chunks of at most `batch`
   (default 1) consecutive pages of one grid (vision encoder, embedding,
   prefill into free slots; prefill writes only the chunk's slots) whenever
   enough slots are free for the next chunk; otherwise the `Decoder` decodes
   all rows until enough of them have finished, hands those back and frees
   their slots. A finished page's row takes the next page while the other rows
   carry on, and a request of more pages than rows keeps its rows full until
   the queue is empty. A `Decoder::run` ends with no step in flight; the next
   one starts from each row's last token, written by the CPU, so a row's
   positions and tokens are those of an uninterrupted decode. A reused slot is
   fully rewritten by prefill (K/V of every prompt position, DeltaNet state
   from zero, conv window), and decode reads only positions it has written.
4. **Buffers per grid.** Vision and prefill buffers exist for one grid at a
   time, one set per grid sized for that grid's largest chunk in the job and
   reused for its smaller chunks (made when its first chunk starts, freed
   before the next grid's are made). Every kernel's extent and offset follow
   the chunk's page count, not the buffer's, and the GEMMs load rows past M as
   zero, so the larger buffer gives the same results.
5. **CPU overlap.** The CPU preparation of the next chunk (decode, resize,
   patchify, and indexing of live hints) runs on a worker thread while the GPU
   encodes and decodes. `Timings::cpu_prep` counts every chunk prepared,
   `prep_wait` the time spent waiting for them.
6. **Failure scopes.** An encoding step that fails (vision, embedding or
   prefill command buffer, or its buffers) fails its chunk's pages and every
   page of its grid still queued, and no further CPU preparation is started
   for that grid (one already started is joined and dropped); an invalid
   prefill token fails its chunk's pages; a decode failure, or an invalid
   decode token, fails the pages decoding at that moment, and the queued pages
   carry on in the freed slots. A failed decode allocation fails the job's
   pages, a failed vision or prefill allocation its grid's. An image that does
   not decode fails alone. The row count under a budget and the failure scopes
   are unit-tested without the GPU (`src/pipeline.rs`).

### 2.4 Batch invariance

Every kernel computes a row's values with the same operations in the same
order whatever the other rows are: matrix-vector products keep one FMA chain
per (row, output); the prefill GEMMs accumulate each output in 8-wide fragment
steps in ascending k whatever the row's tile or the row count; attention
splits are fixed 256-key chunks, not a function of batch size; the argmax
tie-break is fixed. So a page's tokens do not depend on batch size, position in
the job, the prefill batch, or the other pages' grids. Any kernel change must
keep these rules. The tests that hold them are in section 5.

### 2.5 Runaway pages

The model sometimes falls into a loop and would decode to its token limit
(16384), the most expensive thing a page can do: a lone looping row decodes
about 5 ms per step. The runaway guard (`src/repeat.rs`,
`ReadOptions::repeat_span`, default 2048; 0 turns it off) ends a row whose last
2048 tokens repeat one unit of at most 200 tokens (`repeat::SPAN`,
`repeat::MAX_PERIOD`). The row is ended without a stop token, so the page is
read as not stopped (the server's `truncated`), exactly as when it reaches its
token limit. The test is exact on token ids and incremental (a match count per
period, updated per token).

On the 362 synthetic pages of scand's tests (2048^2, every page read alone,
guard off), 12 pages never emit a stop token and decode to the limit,
repeating one line or table row; their reply is `truncated` either way. Among
the 350 pages that stop, the longest exactly periodic tail is 850 tokens
(period 170, a page that repeats one paragraph); every other page stays at or
below 95. The guard therefore never touches a page that stops, and ends every
runaway within 3200 tokens. Seven of the runaway pages, read as one 8-row job,
took 25.2 s of decode GPU time with the guard against 181.5 s without; every
page was still `stopped false`, and each page's tokens were a prefix of its
unguarded tokens.

## 3. Server protocol (`src/serve.rs`, `src/bin/ovis-serve.rs`)

`ovis-serve [--model-dir DIR] [--kv-budget-mib N] [--no-spec]` (defaults
`default_model_dir()` and 5120 MiB, the engine's `kv_budget`) loads the engine
once and then answers batch requests from its parent on stdin/stdout until
stdin closes. `default_model_dir()` is `OVIS_MODEL_DIR`, else scand's model
folder (`~/Library/Application Support/scand/models/ovis`, which
`./install.sh` provisions). Without `--no-spec` the tokenizer of live
proposals loads beside the model (`Engine::load_with_tokenizer`). `--no-spec`
leaves `spec` out of the hello (so a client sends neither it nor hints) and
decodes every request plain, also one that asks for speculative decoding
anyway (its `spec` and `hint_text` are accepted). Anything else on the command
line (an unknown or repeated flag, a missing value, a budget that is not a
whole number from 1) prints the usage to stderr and exits 2. The parent never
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
  unique within the request and each `len` a u64 in 1..=64 MiB; an item may
  carry `hint_text`, a string of at most 32 KiB of UTF-8
  (`serve::MAX_HINT_BYTES`): the page's text from another reader, which
  speculative decoding drafts from (absent: the page's own output only).
  `options` is optional (`null` is not accepted); its keys are `max_pixels`,
  an integer in 200704..=16777216, which becomes `ReadOptions::max_pixels`
  (absent: the engine default, 2880^2), and `spec`, a boolean (absent:
  false): true decodes the request in verify rounds with live proposals
  (`ReadOptions::live`, section 4; same text). An unknown key is a bad
  request. Items are JPEG or PNG bytes.
- **Per-item image limits.** Checked from each item's header before its
  pixels are decoded and before the prompt or any GPU buffer is sized from it
  (section 1.1): no side above 40,000 px, at most 250,000,000 pixels, aspect
  ratio at most 200:1, and a resized grid within `max_pixels`. An item outside
  them, or one that does not decode, gets an `image` error with the reason in
  `detail`; the other items of the request are read as usual.
- **One library call per request.** The handler owns the request and reads the
  pages in place from it (no copy). The server calls
  `Engine::read_pages_timed` once with all the pages of the request and
  `ReadOptions { max_pixels, kv_budget, live, ..ReadOptions::default() }` (16
  decode rows, the runaway guard on; `live`, with the items' hints, only for a
  request that asks for `spec` to a server without `--no-spec`), never per
  page, so the engine keeps its decode rows full across the whole request,
  whatever the pages' grids (section 2.3). `scand` sends up to 64 pages a
  request.
- **Engine panic.** A panic in live proposals' drafting never gets here: the
  engine catches it where a hint is indexed and where a drafter proposes or
  commits, and that page decodes on without it (section 4).
  `serve::serve` catches a panic of the handler call. It still writes that
  request's reply, with every item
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
  (more than 256 items, an item above 64 MiB, payload above 1 GiB; the payload
  is not read) mean the stream is out of step: the server replies and exits 2.
  `bad-request` (well framed; the payload is read and discarded; `type` not
  `"read"`, `id` missing or not a u64, no items, duplicate item ids, an item
  `len` of 0, bad or unknown `options`, a `hint_text` that is not a string or
  is longer than 32 KiB) is answered and the server continues with the next
  frame.
- **Exit status.** 0: end of input exactly at a frame boundary. 1: model load
  failed (or stdout can no longer be written, the parent being gone). 2:
  command line, `framing` or `too-large`. 3: the engine panicked (after the
  `exiting` reply). Malformed input never panics.
- **A closed stdin ends the server.** Stdin is read on a thread of its own
  from the start (`serve::watch_input`); once it ends, a server still loading
  its model or inside a request ends itself `serve::ORPHAN_GRACE` (2 s) later,
  with status 0 and the stderr line `stdin closed while busy: ending`. So a
  server never outlives its client (killed, crashed) by more than that; a
  client closes stdin only once it wants no more replies.
- **stderr.** `ovis-serve: model loaded in 0.12 s`; per request, a line of
  phase timings (`ovis-serve: timings: 8 pages, 8 rows, 1342 steps, 5674
  tokens; prep 0.700 (wait 0.090), vision 9.080, embed 0.000, prefill 4.300,
  decode 9.500 gpu / 9.510 wall, detok 0.002, total 23.100 s`: counts and
  seconds of `Timings`); with `OVIS_PROFILE` set, a profile line
  (`ovis-serve: profile: 787 command buffers; total less phase walls 0.1121 s
  of 11.5214; decode: wall 4.4670, gpu 4.4657, idle after commit 0.0010; ...`:
  the request's total less the sum of its phase walls (a phase wall is a run of
  consecutive command buffers of one phase, first creation to last wait
  return, summed over its runs), and per phase its wall, GPU busy time and GPU
  idle after commit: idle time before a buffer that started on an idle GPU,
  counted from its commit; the request's first buffer and buffers queued
  behind another add none); after a request decoded in live verify rounds, a
  line of their counts (`ovis-serve: spec: 2 pages, 2 with a hint; 428 rounds,
  0 plain steps; 519 page-rounds, 1384 proposed, 893 accepted, 2.721 tokens
  per page-round`: a page-round is one page's strip in a round and emits its
  accepted tokens plus one; `; 1 drafters dropped` follows when a drafter
  panicked); then the request's line (`ovis-serve: request 17: 32 items, 31
  ok, 1 failed, 88.10 s`, with `, engine panicked, exiting` appended after a
  panic) and one per error (`ovis-serve: error framing`). A panic hook prints
  only `ovis-serve: internal error at FILE:LINE`, never the payload.
- **Privacy.** No files are created; images and hints exist only in memory, in
  the frames and the engine. Neither recognised text, hint text nor image bytes
  ever reach stderr or the logs (an item's, the live options' and every
  `lookup_draft` type's `Debug` forms show only lengths and counts).

**What the parent holds the server to** (`scand`'s `src/reader/engine.rs`).
It starts the canonical path of the program (a regular executable owned by the
user or root, not writable by group or others, in a directory with the same
properties) in a new process group with only `HOME`, `TMPDIR` and `USER` in its
environment. A frame that repeats a key in one JSON object is a protocol
failure. The hello must carry all three `limits` as positive integers and
`max_items` at least the reader's batch size; the parent then never sends more
items, bigger items or bigger requests than the smaller of the server's limits
and its own (an item over the item limit fails alone, as an image error). A
reply item must have exactly one of `text` and `error` as a string (`detail` a
string if present, `exiting` a boolean if present). The parent holds at most
one frame from the server that it has not asked for: a frame that arrives
before the request is completely written, or a frame no request asked for, is
a protocol failure. One deadline covers both writing the request
(non-blocking) and reading the reply; on any failure the parent kills the
process group and reaps the leader (never signalling the group after the
leader is reaped), and a reply with `"exiting": true` makes it discard the
server, as after a crash. All servers are killed and reaped when `scand` ends.
A `truncated` item is read by scand as a failed read of that page.

Hints on the scand side: only an `engine:ovis` reader of page scope with
`ovis_spec` takes them, and it sends `spec` and `hint_text` only to a server
whose hello lists `spec` (an older server, or one started with `--no-spec`,
gets the plain request, and once the reader has seen such a hello `scand`
makes no more hints for it). Each hint is the page's Apple Vision text, cut to
32 KiB at a character boundary when it is made, taken out of its page's cell
(released) when the request is built, and hints that would make the header
longer than 1 MiB are left out, from the last item back. The reader starts the
server while Vision reads and builds each request once Vision has read its
pages (or failed them); a page goes without a hint when Vision did not read
it or found no text on it, when the hints would push the header past 1 MiB,
when the wait reaches its last-resort timeout (`HINT_TIMEOUT`, 600 s), or when
the server does not offer `spec`.

## 4. Speculative decoding (verify rounds)

In a verify round of lookup-drafted speculative decoding, each page feeds its
last token plus up to `k` proposed next tokens as extra rows ("a strip") that
share the page's KV slot at positions `len .. len + k`; the outputs that agree
with the proposals are kept, so one GPU step can emit several tokens per page.
**The engine's verify rounds give exactly the tokens of plain decode, whatever
is proposed**, so a hint can change the speed and never the text. They are off
unless a job asks for them: with proposals drafted live from a hint
(`ReadOptions::live`; an `ovis-serve` request with `options.spec`, which
`scand`'s `engine:ovis` sends by default, with each page's Vision text as its
hint), or replayed from a file (`ReadOptions::spec`, `ovis-read
--spec-drafts`, a developer option). With them off, decode issues the plain
loop's dispatches. The three pipeline states they add (`gdn_conv_bank`,
`gdn_step_bank`, `slot_copy`) are compiled at start-up with every other
kernel.

### 4.1 Where proposals come from (`src/spec.rs`)

- **Live** (`ReadOptions::live`, `spec::Live`): each page's drafter
  (`lookup_draft::live::Page`, crate `engine/lookup-draft`) proposes up to
  k = 3 (`spec::LIVE_K`) tokens per round from the page's hint and its own
  output; rounds run while at most 4 pages (`spec::LIVE_MAX_PAGES`) decode
  together, plain steps while more do (section 4.2). The drafter is "combined
  c=4 m=2 no-markup": the last 4 normalised bytes of the output (HTML tags read
  as a space, whitespace runs as one space) looked up in the hint's index, the
  occurrence nearest after the cursor (two binary searches over the 4-byte
  gram's sorted positions, whatever the number of occurrences), its
  continuation (up to 128 bytes, cut back to a space) re-tokenized after the
  last 8 output tokens and taken from where the output's bytes end (none if no
  token boundary falls there); against that, the last 2 or more output tokens
  matched in the page's earlier output (the 256 most recent occurrences of the
  last token, matches up to 32 tokens), the tokens that followed; the longer
  match in bytes wins. After a round the hint cursor moves past the accepted
  tokens' bytes. Both indexes take in only the tokens added since the last
  round, in one pass over them, linear in their number (the first round after
  a long run of plain steps takes them all at once). A page without a hint
  drafts from its own output only.
  Bounds: a hint is cut to 32 KiB (`lookup_draft::live::MAX_HINT_BYTES`) at a
  character boundary and indexed once on the CPU preparation thread, in
  O(n log n) for n bytes: its normalised text (never longer than the hint) and
  one array of every 4-byte gram's end position sorted by gram
  (`lookup_draft::CharSource`; 4 bytes per byte of text), two allocations, at
  most 5 x 32 KiB = 160 KiB per page whatever the text; a page's own-output
  index and normalised text grow with its output (at most its token limit);
  the tokenizer's cache of pre-tokens is cleared past 16384 entries
  (`lookup_draft::bpe::MAX_CACHE`). The tokenizer (`tokenizer.json`, encode) is
  loaded once per engine (`ovis-serve` loads it beside the model), at the
  latest before the first job that asks for live proposals is sized. The
  proposals are those of `panel draft`'s simulation of the same drafter for
  the same tokens and hint: both run `lookup_draft::State`.
- **Replayed** (`ReadOptions::spec`, developer option): `panel draft
  --dump-drafts DIR` writes, for the same drafter at k = 2, 3, 4, the draft for
  every output position of every page (text format documented in
  `src/spec.rs`), and `ovis-read --spec-drafts FILE --rows P` replays them
  while at most 16 pages decode. A file's page token counts stop at the card's
  16384-token limit, so no file can size a page's proposal table.

k is 1 to 4 (`spec::MAX_K`): the drafts file parser, both options,
`Slots::with_bank_groups` and the decoder each refuse more.

### 4.2 How a round runs (`src/text.rs`)

- **Round** (`Text::verify_round`, one synchronous command buffer): each page
  feeds its last token plus up to k proposals at positions `len .. len + w` of
  its own slot. Rows are position-major, widest strip first (`round_layout`):
  position j of every strip at least j + 1 wide is one contiguous block. Every
  kernel except the DeltaNet conv and state step runs unchanged once over all R
  rows. R is at most 16 (`MAX_ROUND_ROWS`; `verify_round` refuses more): the
  decoder cuts the widest strips until a round fits min(16, decode rows).
- **Policy** (`Decoder::set_live`, `Decoder::set_spec`): while more pages are
  live than rounds take (4 live, 16 replayed), the decoder canonicalises them
  and runs plain two-deep steps until enough finish, then verify rounds; a
  decoder run that starts with more (pages join between runs as rows free up)
  goes back to plain steps. So a job's mode follows the pages decoding at each
  moment: a 16-row job runs plain steps until its last 4 pages, a job of 1 to 4
  pages runs rounds throughout. The decode buffers hold max(rows, min(16,
  groups (k + 1))) rows.
- **DeltaNet in a strip.** The conv and state step run once per position block
  on `gdn_conv_bank` / `gdn_step_bank`, line-for-line copies of the decode
  kernels that load the state from one index and store it to another.
  Attention runs unchanged: `attn_prep_dec` writes every row's K/V before the
  split attention reads keys `0 ..= len + j`. Its dispatch width and kernel
  come from every row of the round, each strip position counted at its own
  length `len + j` (`Text::round_keys`): the width is the live width of the
  longest row, `ceil((max(len + j) + 1) / 256)`, and the working splits `S`
  that pick the kernel sum `ceil((len + j + 1) / 256)` over all rows. Each
  row's threadgroups past its own splits return at once, as in a plain step.
  (Taken from the strips' first rows instead, a strip whose later rows cross a
  multiple of 256 keys would leave their last split unwritten.)
- **State banks** (`Slots::with_bank_groups`): groups of k pseudo-slots after
  the real ones (20.2 MB each, counted with the KV cache against `kv_budget`:
  rows are cut until both fit, and a live job whose banks do not fit at one row
  decodes plain), one group per page that can be in rounds at once: min(rows,
  4) live, min(rows, 16) replayed, so a 16-row live job holds 4 x 3 banks
  (242 MB). A page takes a free group when it enters rounds and gives it back
  when it is canonicalised (plain steps, or its slot handed back). Position 0
  reads the row's selected bank and writes bank 0 (the slot's own state,
  whatever the group); position j reads bank j - 1 of the page's group and
  writes bank j. Two strips of one round on one group, or a group past the
  slots', are refused. A row's selector is 0 when it is added (prefill writes
  bank 0); after a round that consumed m inputs it is m - 1. Selected banks are
  copied back to the slot (`slot_copy`, raw words) before any plain step and
  before a finished row's slot is handed back.
- **Fold** (`Decoder::set_spec`): each row's verified ids, in the original row
  order, one at a time through the token check, the stop and limit test and
  `Guard::push`, exactly as `step_until`; output j counts only if proposal j
  equals output j - 1. A proposal is cut to the tokens the row may still emit,
  so its KV writes stay inside `add`'s capacity check. Tokens, stop index and
  guard index are those of plain decode; a command error or invalid token
  fails the pages decoding in that round, as a plain step fails those in its
  step.
- **Failures of live proposals** (`Engine::run`, `Decoder::rounds`). They are
  an optimisation, so nothing that goes wrong in them fails or changes a page.
  The tokenizer loads before the job is sized; a tokenizer that does not load,
  state banks that do not fit `kv_budget` even at one row, or slots and decode
  buffers for them that cannot be allocated (freed before the retry) leave the
  job exactly plain: plain rows and buffers, no hint indexed, no round. A panic
  while a page's hint is indexed drops that hint (`catch_unwind` per page on
  the preparation thread). A panic in a drafter's `propose` or `commit`
  (`catch_unwind` in the decoder) drops that page's drafter and the tokenizer
  cache the drafters share, either of which may be half-updated; the page
  decodes on without proposals (rounds of one row for it, its plain tokens) and
  the others draft on with a new cache (`DecodeStats::dropped`, the `spec:`
  line's `drafters dropped`). Replayed proposals keep their own sizing: one row
  at least, banks over budget or not, and an allocation error fails the job.
- **Developer switch** `OVIS_DECODE_ONE_DEEP=1` (read when the model loads):
  the plain `Decoder` loop waits for each step's tokens before it commits the
  next, instead of keeping two steps in flight, to measure the host gap a loop
  that must read every step back would pay. The tokens are the same. It
  changes the plain loop's host scheduling whether verify rounds are on or off.

### 4.3 Tests (`tests/spec_rounds.rs`, GPU)

- Per strip position, byte comparison of argmax, residual stream, written
  DeltaNet state and conv window, and reachable KV prefix against the same
  inputs fed one at a time by the production decode step to a scratch copy of
  the page, for two pages decoding together: full, partial and zero acceptance,
  two rejections in a row, strips of 1 to 5 positions, KV past the logical
  length and every attention split filled with NaN before every round, the
  selected bank read by the next round, canonicalisation then plain steps, and
  a slot reused by a new page while its banks hold the old page's state.
  Strips of 5 cross positions 255/256/257 and 511/512/513 with the crossing
  page the longest of its round, so attention sized from the strips' first rows
  fails the comparison; every round's dispatch width and working splits are
  also checked against all strip rows (`Text::round_attn`).
- Whole jobs (five crops at 1024^2, 1 and 2 rows, finished pages' slots
  reused) with perfect, wrong, mixed and no proposals at k = 2, 3, 4 give each
  page its plain tokens, including stops, per-page token limits and the
  runaway guard firing inside a strip. A job of 17 pages at 17 rows gives plain
  tokens with plain steps first and then rounds of at most 16 rows; a round of
  17 rows, k above 4, more than 4 banks, two strips on one group of banks, a
  group past the slots' groups and more groups than slots are refused.
- Whole jobs with live proposals (five crops at 1024^2) give each page its
  plain tokens whatever the hints hold: its own text, none, empty, another
  page's text, its own text with every 7th character changed, another language,
  37 KB of one character (cut to the 32 KiB bound), control characters and tag
  soup; at 1, 2, 4 and 5 rows, and in jobs that switch from plain steps to
  rounds and back as pages finish and queued pages join.
- A GPU unit test (`pipeline::tests`, faults injected on the test's thread by
  `src/fault.rs`) gives three pages their plain tokens with no fault and with
  each failure of live proposals (section 4.2): the tokenizer, the allocation,
  a budget that holds one row but not its banks, a hint whose indexing panics,
  and a drafter that panics in `propose` or in `commit`. Unit tests refuse a
  decode row table with two rows of one slot, recurrent copies that write a
  state twice or write one another pair reads, and profiling tables that write
  a KV position or a recurrent state twice.
- On the 362 synthetic pages of scand's tests, replayed proposals (k = 3, 1
  and 2 rows) and live proposals (`ovis-read --spec-live --hints DIR --rows 4`,
  each page's hint Vision's text as `panel draft --dump-hints` writes it) give
  token files identical to plain decode on 362 of 362 pages, the 12 runaways
  included. The live drafter makes the dumped proposals at every round start
  (`panel draft --dump-drafts` checks the engine's drafter round by round
  against its dump: 0 of 111,701 round starts differ at k = 3).

### 4.4 Speed

Measured on synthetic pages at 2048^2 on an M3 Max (each configuration started
below 60 C GPU, interleaved with its plain run, median of 3 repeats). While
every page's strip fits a round uncut (P (k + 1) <= 16), acceptance depends on
the proposals alone: 2.42 tokens per page-round at k = 3 on the 362 synthetic
pages with Vision's text as hints; past that the widest strips are cut to 16
rows and fewer tokens are accepted per page-round.

| pages decoding together (P) | k = 2 | k = 3 | k = 4 |
|---|---|---|---|
| 1 | 1.60x | 1.73x | 1.73x |
| 2 | 1.46x | 1.55x | 1.47x |
| 4 | 1.27x | 1.28x | 1.26x |

(Decode wall time of plain decode over verify-round decode.) k = 3 is the best
or level at every P, which is why `LIVE_K` is 3. Host time per round (wall
minus GPU, one round in flight) is 0.36 to 0.40 ms, about 5% of wall at P = 1;
plain decode keeps two steps in flight and shows none. The per-position
DeltaNet dispatches (`bench --spec-a1`) cost 0.14 to 0.31 ms, 2.5 to 4.1% of a
round at P = 1 and under 2% at P = 2 and 4, so no fused verify kernels are
needed.

Through scand (`scand process`, default `--ovis-spec` against `--no-ovis-spec`,
the same synthetic pages as documents of 1, 2, 4 and 10 pages), the whole run
was 1.05x (10-page documents) to 1.28x (1-page documents) faster, and the page
requests' decode wall 1.19x to 1.74x faster. The readings were identical with
and without it on every page compared (all 362 synthetic pages as documents of
2 pages).

## 5. Correctness tests

Tolerances compare against mlx-vlm 0.8.3 with every bf16 parameter widened to
f32 (`ref/ovis_ref.py dump --f32`), so a bound reflects only summation order
and transcendental differences. Error metric: `max|engine - ref| / max|ref|`
per stage, with the reference's own pixels or embeddings as input so that each
stage is checked in isolation.

| test | what it checks |
|---|---|
| `tests/parity.rs` | Preprocessing: grid, pixels (PNG bit-exact; JPEG within 16/255, since the engine's decoder and the reference's differ slightly), prompt ids, MRoPE positions and rope delta. Vision stages (patch embed, block 0, the 12 blocks' residual, vision output, `inputs_embeds`) on the F32 path (tolerance 2e-3 on every stage) and the Mixed path (3e-2 on outputs, 6e-2 on the pre-merger residual, whose few outlier channels reach about 3e3), for the small cases (PNG and JPEG, upright and rotated) and the three synthetic pages in one batch. `ovis_ref.py crossdecode` checks the engine's visual tokens end to end through mlx-vlm's decoder. |
| `tests/text_parity.rs` | Text decoder fed the reference's f32 `inputs_embeds`: hidden states after layers 0, 3 and 23 and the last-position logits (tolerance 2e-3 for the small cases, 3e-2 for the pages, three pages in one prefill batch); decode token for token against mlx-vlm's greedy output at batch sizes 1, 2, 3 and 8; `decode_attention_kernels_agree_bitwise` (section 2.2); and `mixed_grid_job_matches_pages_read_alone`: a job of crops with four different grids at 1024^2 (three crops share one, plus an item that is not an image), where each page's tokens equal those it gets read alone, with a row per page, with prefill chunks of 2 and 3 rows, with chunks of 2 and 2 rows (pages join rows of other grids as rows free up; a chunk of 1 runs on buffers sized for 2), with a KV budget that leaves one row, and with one that fits two rows. |
| `tests/detok.rs` | The reference tokens of every case decode to text byte-identical to Hugging Face `tokenizer.decode`. |
| `tests/serve_protocol.rs` | The loop with an in-memory reader and writer and a fake handler: framing, limits, bad requests followed by a valid one, malformed `spec` and `hint_text` among them, id mapping, one handler call per request with the item bytes moved in, hints of any UTF-8 up to the bound reaching the handler as sent, no hint text in the log lines, a panicking handler (reply with `exiting`, nothing more read, status 3), model hash. |
| `tests/serve_gpu.rs` | Spawns the binary with only `HOME`, `TMPDIR` and `USER` in its environment (`env_clear`; Metal needs nothing more), sends two batches (`max_pixels` 2048^2), the first with an item declaring 50000 x 50000 and a 201:1 strip that must fail alone as `image` errors, and checks each text against the in-process library call for the same pages and options; then the first batch again with `spec` and hints (its own text, another, empty, control characters) must get the same reply, with one `spec:` line and no hint text on stderr; a server started with `--no-spec` lists no options in its hello and reads a `spec` request plain. |
| `tests/spec_rounds.rs` | Verify-round exactness (section 4.3). |
| unit tests (`src/`) | Preprocessing against a port of the processor, grid limits, the row count under a KV budget and the failure scopes (no GPU), the runaway guard, the drafts file parser. |

The parity tests need the model and the reference dumps (section 9). Without
the dumps, the tests that compare against them (`tests/detok.rs`,
`tests/parity.rs` and the two parity tests of `tests/text_parity.rs`) print a
`SKIPPED:` line naming the directory and pass; `OVIS_REQUIRE_REF=1` turns that
into a failure, for a run that must check parity (any change to a kernel or to
preprocessing). The GPU tests of `serve_gpu.rs` and `pipeline::tests` fail
without the model unless `ENGINE_SKIP_GPU_TESTS=1`, which prints `SKIPPED:` and
passes.

## 6. Memory

- **Weights:** `model.safetensors` (about 1.0 GB) is mapped, not copied: Metal
  reads it in place through a no-copy buffer over the mapping.
- **Decode slots:** the KV cache of `rows x cap x 12 KiB`, kept within
  `kv_budget` (default 5 GiB; fewer rows when it does not fit, one row at
  least), plus 20 MB of DeltaNet and conv state per row, plus, for a live
  speculative job, 20.2 MB per state bank (counted against the same budget).
  All slots share one capacity (longest prompt + largest token limit + 1), so
  a short-prompt page in a job with a long one reserves the long one's. At
  scand's defaults (2048^2, prompt 4142, 16384-token limit) 16 rows need 16 x
  20527 x 12 KiB = 3.76 GiB; at 2880^2 (prompt 8083) 4.48 GiB.
- **Vision and prefill buffers:** one set per grid at a time, sized for the
  grid's largest chunk (section 2.3). At 2880^2 a page uploads 98 MB of pixels
  plus a 98 MB position table per job.
- **Hints:** at most 160 KiB per page of drafter index (section 4.1).
- **Total:** `ovis-serve` peaks at 5.6 to 5.9 GB during a job. A server holds
  its model only while a `scand worker` is running jobs (section 0).

## 7. Performance

Reference figures for one 2545x3328 letter-type synthetic page on an M3 Max, GPU
seconds from command-buffer timestamps, each configuration started after 150 s
idle (sustained load slows this GPU, so repeat a timing after an idle gap). The
CPU phase of a page (decode, resize, patchify) is about 0.12 s and overlaps GPU
work except for a job's first chunk.

| phase | 2880^2 | 2048^2 (scand default) |
|---|---|---|
| vision (12 blocks, merger, embed) | 4.03 s | 1.17 s |
| prefill | 1.16 s | 0.54 s |

- **Vision** is attention-bound: attention is 3.45 s (86%) of the 4.03 s at
  2880^2 (0.287 s per block, 10.8 TFLOP/s), the GEMMs run at 10.9 to 11.4
  TFLOP/s (fc1 + GELU 0.165 s, fc2 0.158 s, qkv 0.120 s, proj 0.041 s per
  page), and LayerNorm, RoPE, patch embed and merger together are about 0.1
  s. At 2048^2 attention is 0.87 s (75%) of 1.16 s. Batching pages does not
  help the vision encoder: it is compute bound and attention is per page.
- **Prefill** at 2880^2: all GEMMs 0.73 s at 10.6 TFLOP/s; MLP 34%, DeltaNet
  in-projections 19%, full attention (`attn_prefill`, 6.1 TFLOP/s) 19%, DeltaNet
  scan 13%.
- **Decode** is weight-read bound: one row reads about 0.8 GB per step. At
  context 8083 with slots sized for 16384 tokens, a step takes 4.9 / 6.9 / 10.2 /
  16.1 ms at 1 / 4 / 8 / 16 rows, so the cost per row-token falls from 4.9 ms
  alone to 1.0 ms at 16 rows; continuous batching exploits this. Attention over
  the KV cache grows with rows and context, the weight reads do not.
- **Resolution** is the largest lever: going from 2880^2 to 2048^2 cuts vision
  from 4.03 to 1.17 s and prefill from 1.16 to 0.54 s per page.

## 8. Profiling

Apple GPUs sample counters only at stage (pass) boundaries, so per-dispatch
timestamps inside one compute pass are not available through the Metal 3 API.
`src/profile.rs` and the hooks in `src/sys.rs` give two levels, read from
`OVIS_PROFILE` when the model loads:

- `OVIS_PROFILE=cb`: the command-buffer timeline only (creation, commit,
  `GPUStartTime`/`GPUEndTime`, CPU blocked in waits, readback and upload
  time). Encoding is unchanged.
- `OVIS_PROFILE=1` (any value other than `cb`, `0`, `off`): also every
  dispatch, each in its own compute pass of the same command buffer with start
  and end timestamps in an `MTLCounterSampleBuffer`, resolved after the wait.
  This serialises dispatches that the serial encoder would not overlap anyway,
  and adds a pass boundary per dispatch; decode, with its many tiny
  dispatches, is the phase it distorts (compare with a `cb` run).
- Unset, `0` or `off`: nothing is recorded; each hook is one branch on an
  `Option`. `OVIS_PROFILE_TRACE=FILE` writes the timeline as CSV.

`ovis-read` prints the report for the measured runs (warm-up excluded) and a
digest of all output tokens per run, so profiled and unprofiled runs can be
compared. Every dispatch carries a tag `phase.class` (`e.tag(...)` in
`vision.rs` and `text.rs`). Independent passes can run concurrently, so the
"GPU s" columns split overlapping time evenly between the passes active at each
instant; classes then add up to the union of the phase's spans.

## 9. Reproduce

Build and run from `engine/ovis` (a standalone workspace; `scand`'s
`./install.sh` builds `ovis-serve` there with `--target-dir target`). Metal and
MLX commands need the GPU, which a command sandbox hides. `S` is a scratch
directory; nothing below writes into the repository except `cargo` into
`target/`.

```sh
S=$TMPDIR/engine-ovis
cd engine/ovis
cargo build --release

# Tests (parity needs the dumps below; without them it is skipped), lints
OVIS_REQUIRE_REF=1 cargo test --release -- --nocapture --test-threads 1
cargo clippy --release --all-targets && cargo fmt --check

# Read pages; timings per phase, repeat-page check, token digest
F=ref/fixtures
./target/release/ovis-read --raw --runs 5 --warmup 1 $F/page_letter.jpg
./target/release/ovis-read --raw --truth --max-pixels 4194304 --out $S/acc $F/page_*.jpg
./target/release/ovis-wer $F/page_ids.txt $S/acc/page_ids_jpg.md

# Mixed grids: ref/fixtures/mixed holds the 6 synthetic pages cropped to their ink and
# scaled so their smallest print is 16 px. Add --kv-budget-mib N to see the rows a budget leaves.
C=$F/mixed
./target/release/ovis-read --raw --runs 5 --warmup 1 $C/page_*.png

# Per-op profiles and kernel sweeps
./target/release/bench --runs 5 --profile $F/page_letter.jpg
./target/release/bench --runs 5 --profile-text --max-tokens 16384 $F/page_letter.jpg
./target/release/bench --attn-sweep --context 8083 --runs 5 --max-tokens 16384 $F/page_letter.jpg
OVIS_PROFILE=cb ./target/release/ovis-read --raw --runs 5 --warmup 1 --max-pixels 4194304 $F/page_letter.jpg

# Speculative decoding (section 4): proposals and hints from tools/panel, which needs
# the private page set (its page list, scand run and plain-token directory)
(cd ../../tools/panel && cargo run --release -- draft --pages PAGES.tsv --run SCANDRUN \
  --tokens PLAIN_TOKENS_DIR --tokenizer MODEL_DIR/tokenizer.json \
  --dump-drafts $S/drafts --dump-hints $S/hints)
./target/release/ovis-read --max-pixels 4194304 --warmup 0 --rows 2 --spec-drafts $S/drafts/drafts-k3.txt --out $S/spec IMAGE...
./target/release/ovis-read --max-pixels 4194304 --warmup 0 --rows 4 --spec-live --hints $S/hints --out $S/live IMAGE...
./target/release/bench --spec-a0 --max-pixels 4194304 --max-tokens 16384 --settle 10 --a0-out $S/a0.tsv $F/page_letter.jpg
./target/release/bench --spec-a1 --max-pixels 4194304 --max-tokens 16384 --reps 20 --settle 10 $F/page_letter.jpg

# Metal System Trace (Instruments) of one page
xcrun xctrace record --template 'Metal System Trace' --output $S/ovis.trace \
  --launch -- ./target/release/ovis-read --raw $F/page_letter.jpg
```

`ref/render_pages.sh` renders the synthetic 2545x3328 pages of `ref/fixtures`
(ImageMagick; the outputs are committed, all text is invented).

**Reference dumps.** The parity tests compare against dumps made by the Python
oracle `ref/ovis_ref.py` on mlx-vlm 0.8.3 and mlx 0.32.5:

```sh
uv venv $S/venv --python 3.12 && uv pip install --python $S/venv mlx-vlm==0.8.3 mlx==0.32.5
V=../../tests/fixtures/vision
# writes $S/refdump/{bf16,f32}/<image>/{*.f32,*.i32,index.json,text.md}
$S/venv/bin/python -I ref/ovis_ref.py dump $V/upright.png $V/rotated.png $V/upright.jpg $V/rotated.jpg \
  $F/page_letter.jpg $F/page_dense.jpg $F/page_codes.jpg --out $S/refdump --f32
```

The script loads the model from LM Studio's model folder (`MODEL` in the
script). Its other subcommands (`bench`, `sweep`, `lmstudio`, `sdpa`,
`crossdecode`, `asterisks`; the header of the script lists them) time or probe
mlx-vlm and LM Studio; `bench --mlx FILE` prints the engine's timings next to
the output of `ovis_ref.py bench`. The dumps are not in the repository. Python
is debt: the engine does not need it to run, and the script is kept only to
regenerate the dumps; delete it once they are frozen as golden files.

`OVIS_MODEL_DIR` overrides the model directory (default: scand's model
folder, which `./install.sh` provisions; opened read-only, each pinned file
once, and read and mapped from those descriptors; in scand's model folder each
is first checked against what the install verified, by scand's
`src/models/pin.rs` compiled in as `pin`, and a changed file is refused,
naming `./install.sh`); `OVIS_REF_DIR` overrides the dump directory (default:
`engine-ovis/refdump` in the system temporary directory, the `$S/refdump`
above).

## 10. What the engine leaves out

This use lets the engine drop the features of a generic runtime:

- Sampling, temperature, repetition penalties: greedy argmax only.
- Tokeniser encode and chat templating for the prompt: the prompt is fixed ids
  (`src/prompt.rs`); the main path needs only a detokeniser. The encoder in
  `lookup-draft` exists for live proposals only.
- Variable image counts and sizes inside one sequence: one page per sequence;
  pages of one vision and prefill batch share a grid, so a request with mixed
  page shapes is encoded in chunks of one grid each and decoded together.
- Video and the temporal axis of the ViT: folded into the patch weights.
- Paged KV cache, prompt cache, multi-token-prediction heads (absent from this
  checkpoint), MoE. Speculative decoding is lookup-drafted only (no draft
  model), opt-in per request (section 4).
- Streaming output, stop strings: the engine stops on token ids 248044 and
  248046 only.
- Thinking mode: the empty think block is part of the fixed prompt.

For decode (bandwidth bound) the text weights stay int8: f16 weights would
double the bytes per step (about 1.5 GB against 0.8 GB). For prefill (compute
bound, thousands of rows per page) the GEMM tile loader dequantises int8 tiles
to f16 in threadgroup memory, which costs no extra memory (a one-time f16 copy
of the text weights would cost about 1.5 GB). The vision tower is bf16 in the
file; the engine runs it with f16 operands and f32 accumulation.
