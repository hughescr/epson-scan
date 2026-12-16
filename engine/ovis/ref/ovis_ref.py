#!/usr/bin/env python3
# OvisOCR2 reference oracle on mlx-vlm.
#
# THROWAWAY ORACLE. The project treats Python as debt to retire. This script
# exists only to produce reference tensors and baseline timings for the Rust +
# Metal engine in engine/ovis/. Do not build on it. Delete it once the Rust
# engine has its own golden files and no longer needs mlx-vlm to regenerate them.
#
# Subcommands
#   dump  IMAGE... --out DIR   write per-stage tensors (little-endian f32/i32 +
#                              index.json) for the bf16 production path and an
#                              f32 path, plus greedy tokens and decoded text.
#   bench IMAGE... --out FILE  per-phase wall times (min of N runs), stock
#                              mlx_vlm.generate and batch_generate timings.
#   asterisks IMAGE            print only the shapes of masked-number patterns
#                              (e.g. "3-2-4") in the output, never the text.
#   lmstudio IMAGE... --out FILE  time LM Studio's local server.
#   sweep IMAGE... --out FILE  resolution sweep over --max-pixels-list.
#   sdpa                       time MLX's fused attention on the ViT shape.
#   crossdecode IMAGE...       decode the engine's visual tokens with mlx-vlm's
#                              text decoder and compare with the reference.
#
# Run outside the macOS command sandbox (Metal is unavailable inside it).
import argparse
import json
import os
import re
import sys
import time

import mlx.core as mx
import numpy as np
from PIL import Image

MODEL = os.path.expanduser("~/.lmstudio/models/sahilchachra/ovisocr2-int8-mlx")

# Verbatim from the ATH-MaaS/OvisOCR2 model card (vLLM example), including the
# leading newline. The card splits "<img" as '<' + 'img' only to dodge HTML
# rendering; the string value is the concatenation.
PROMPT = (
    "\nExtract all readable content from the image in natural human reading order "
    "and output the result as a single Markdown document. For charts or images, "
    'represent them using an HTML image tag: <img src="images/bbox_{left}_{top}_{right}_{bottom}.jpg" />, '
    "where left, top, right, bottom are bounding box coordinates scaled to [0, 1000). "
    "Format formulas as LaTeX. Format tables as HTML: <table>...</table>. "
    "Transcribe all other text as standard Markdown. "
    "Preserve the original text without translation or paraphrasing."
)
# Model card: min_pixels 448*448, max_pixels 2880*2880 (overrides the
# preprocessor_config.json defaults 65536 .. 16777216).
MIN_PIXELS = 448 * 448
MAX_PIXELS = 2880 * 2880
IM_END = 248046
ENDOFTEXT = 248044
STOP_IDS = (IM_END, ENDOFTEXT)


def load_model():
    from mlx_vlm import load

    t0 = time.perf_counter()
    model, processor = load(MODEL)
    mx.eval(model.parameters())
    return model, processor, time.perf_counter() - t0


def render_prompt(processor):
    messages = [
        {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": PROMPT}]}
    ]
    return processor.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
    )


def preprocess(processor, prompt_text, images, min_pixels, max_pixels):
    out = processor(
        images=images,
        text=[prompt_text] * len(images),
        min_pixels=min_pixels,
        max_pixels=max_pixels,
        padding=True,
    )
    return out


def vision_stages(model, pixel_values, grid_thw):
    """Re-runs VisionModel.__call__ step by step, keeping intermediates."""
    vt = model.vision_tower
    dtype = vt.patch_embed.proj.weight.dtype
    x = vt.patch_embed(pixel_values.astype(dtype))
    pos = vt.fast_pos_embed_interpolate(grid_thw)
    x = x + pos
    rot = vt.rot_pos_emb(grid_thw)
    seq = x.shape[0]
    x = x.reshape(seq, -1)
    rot = rot.reshape(seq, -1)
    lens = [int(t) * int(h) * int(w) for t, h, w in grid_thw.tolist()]
    cu = mx.array(np.concatenate([[0], np.cumsum(lens)]).astype(np.int32))
    stages = {"patch_embed": x}
    for i, blk in enumerate(vt.blocks):
        x = blk(x, cu_seqlens=cu, rotary_pos_emb=rot)
        if i == 0:
            stages["block0"] = x
    stages["blocks_out"] = x
    stages["vision_out"] = vt.merger(x)
    return stages


def greedy(model, input_ids, inputs_embeds, position_ids, rope_deltas, max_tokens,
           capture=None, timings=None):
    lm = model.language_model
    cache = lm.make_cache()
    t0 = time.perf_counter()
    out = lm(
        input_ids,
        inputs_embeds=inputs_embeds,
        cache=cache,
        position_ids=position_ids,
        rope_deltas=rope_deltas,
        capture_layer_ids=capture,
    )
    logits = out.logits[:, -1, :].astype(mx.float32)
    tok = mx.argmax(logits, axis=-1)
    mx.eval(tok, logits)
    t1 = time.perf_counter()
    first_logits = logits[0]
    hidden = out.hidden_states
    tokens = [int(tok.item())]
    # Pipelined decode: queue step n+1 before reading step n, like generate_step.
    y = tok
    while len(tokens) < max_tokens and tokens[-1] not in STOP_IDS:
        o = lm(y[:, None], cache=cache, rope_deltas=rope_deltas)
        y = mx.argmax(o.logits[:, -1, :], axis=-1)
        mx.async_eval(y)
        tokens.append(int(y.item()))
    t2 = time.perf_counter()
    if timings is not None:
        timings["prefill_s"] = t1 - t0
        timings["decode_s"] = t2 - t1
        timings["decode_tokens"] = len(tokens) - 1
    return tokens, first_logits, hidden


def write_tensor(dirpath, index, name, arr, dtype="f32"):
    a = np.asarray(arr.astype(mx.float32) if dtype == "f32" else arr.astype(mx.int32))
    a = np.ascontiguousarray(a.astype("<f4" if dtype == "f32" else "<i4"))
    fname = f"{name}.{dtype}"
    a.tofile(os.path.join(dirpath, fname))
    index["tensors"][name] = {"file": fname, "dtype": dtype, "shape": list(a.shape)}


def to_f32(model):
    from mlx.utils import tree_map

    params = tree_map(
        lambda p: p.astype(mx.float32) if p.dtype == mx.bfloat16 else p, model.parameters()
    )
    model.update(params)
    mx.eval(model.parameters())


def cmd_dump(args):
    model, processor, load_s = load_model()
    prompt_text = render_prompt(processor)
    tok = processor.tokenizer
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "prompt.txt"), "w") as f:
        f.write(prompt_text)
    variants = ["bf16", "f32"] if args.f32 else ["bf16"]
    for variant in variants:
        if variant == "f32":
            to_f32(model)
        for path in args.images:
            name = os.path.basename(path).replace(".", "_")
            d = os.path.join(args.out, variant, name)
            os.makedirs(d, exist_ok=True)
            img = Image.open(path).convert("RGB")
            inp = preprocess(processor, prompt_text, [img], args.min_pixels, args.max_pixels)
            input_ids = mx.array(inp["input_ids"])
            pv = mx.array(inp["pixel_values"])
            grid = mx.array(inp["image_grid_thw"])
            index = {
                "image": os.path.basename(path),
                "variant": variant,
                "orig_hw": [img.height, img.width],
                "grid_thw": [int(v) for v in inp["image_grid_thw"][0]],
                "min_pixels": args.min_pixels,
                "max_pixels": args.max_pixels,
                "tensors": {},
            }
            write_tensor(d, index, "pixel_values", pv)
            write_tensor(d, index, "input_ids", input_ids[0], "i32")
            st = vision_stages(model, pv, grid)
            mx.eval(st)
            for k, v in st.items():
                write_tensor(d, index, k, v)
            feats = model.get_input_embeddings(input_ids, pv, image_grid_thw=grid)
            emb, pos, deltas = feats.inputs_embeds, feats.position_ids, feats.rope_deltas
            mx.eval(emb, pos, deltas)
            img_mask = np.asarray(input_ids[0]) == model.config.image_token_id
            diff = float(mx.max(mx.abs(emb[0][mx.array(np.nonzero(img_mask)[0])].astype(mx.float32)
                                     - st["vision_out"].astype(mx.float32))).item())
            index["check_scatter_maxabs"] = diff
            write_tensor(d, index, "inputs_embeds", emb[0])
            write_tensor(d, index, "position_ids", pos[:, 0, :], "i32")
            index["rope_delta"] = int(deltas.reshape(-1)[0].item())
            capture = [0, 3, 23]
            tokens, first_logits, hidden = greedy(
                model, input_ids, emb, pos, deltas, args.max_tokens, capture=capture
            )
            write_tensor(d, index, "first_logits", first_logits)
            for li, h in zip(capture, hidden or []):
                write_tensor(d, index, f"layer{li}_out", h[0])
            write_tensor(d, index, "tokens", mx.array(tokens), "i32")
            text = tok.decode([t for t in tokens if t not in STOP_IDS])
            index["n_tokens"] = len(tokens)
            index["stopped"] = tokens[-1] in STOP_IDS
            with open(os.path.join(d, "text.md"), "w") as f:
                f.write(text)
            with open(os.path.join(d, "index.json"), "w") as f:
                json.dump(index, f, indent=1)
            print(f"[{variant}] {name}: grid={index['grid_thw']} L={input_ids.shape[1]} "
                  f"tokens={len(tokens)} stopped={index['stopped']} scatter_check={diff}",
                  flush=True)


def mib(x):
    return round(x / (1 << 20), 1)


def cmd_bench(args):
    from mlx_vlm import batch_generate, generate

    model, processor, load_s = load_model()
    prompt_text = render_prompt(processor)
    tok = processor.tokenizer
    res = {"load_s": load_s, "runs": args.runs, "min_pixels": args.min_pixels,
           "max_pixels": args.max_pixels, "max_tokens": args.max_tokens, "pages": {}}
    for path in [] if args.skip_single else args.images:
        name = os.path.basename(path).replace(".", "_")
        rows = []
        for _ in range(args.runs):
            mx.reset_peak_memory()
            t = {}
            t0 = time.perf_counter()
            img = Image.open(path).convert("RGB")
            img.load()
            t["jpeg_decode_s"] = time.perf_counter() - t0
            t0 = time.perf_counter()
            inp = preprocess(processor, prompt_text, [img], args.min_pixels, args.max_pixels)
            input_ids = mx.array(inp["input_ids"])
            pv = mx.array(inp["pixel_values"])
            grid = mx.array(inp["image_grid_thw"])
            mx.eval(input_ids, pv)
            t["preprocess_s"] = time.perf_counter() - t0
            t0 = time.perf_counter()
            vis, _ = model.vision_tower(pv.astype(mx.bfloat16), grid)
            mx.eval(vis)
            t["vision_s"] = time.perf_counter() - t0
            t0 = time.perf_counter()
            feats = model.get_input_embeddings(
                input_ids, pv, image_grid_thw=grid, cached_image_features=vis
            )
            mx.eval(feats.inputs_embeds, feats.position_ids)
            t["embed_merge_s"] = time.perf_counter() - t0
            tokens, _, _ = greedy(model, input_ids, feats.inputs_embeds, feats.position_ids,
                                  feats.rope_deltas, args.max_tokens, timings=t)
            t0 = time.perf_counter()
            text = tok.decode([x for x in tokens if x not in STOP_IDS])
            t["detok_s"] = time.perf_counter() - t0
            t["prompt_tokens"] = int(input_ids.shape[1])
            t["image_tokens"] = int(np.prod([int(v) for v in inp["image_grid_thw"][0]]) // 4)
            t["peak_mem_mib"] = mib(mx.get_peak_memory())
            t["total_s"] = sum(v for k, v in t.items() if k.endswith("_s"))
            t["chars"] = len(text)
            rows.append(t)
            print(name, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in t.items()},
                  flush=True)
        keys = [k for k in rows[0] if k.endswith("_s")]
        summary = {k: {"min": min(r[k] for r in rows), "max": max(r[k] for r in rows)} for k in keys}
        summary["decode_tokens"] = rows[0]["decode_tokens"]
        summary["prompt_tokens"] = rows[0]["prompt_tokens"]
        summary["image_tokens"] = rows[0]["image_tokens"]
        summary["peak_mem_mib"] = max(r["peak_mem_mib"] for r in rows)
        dmin = summary["decode_s"]["min"]
        summary["decode_tok_per_s"] = rows[0]["decode_tokens"] / dmin if dmin else None
        summary["prefill_tok_per_s"] = rows[0]["prompt_tokens"] / summary["prefill_s"]["min"]
        # Stock mlx_vlm.generate on the same input, for comparison with the manual loop.
        stock = []
        for _ in range(0 if args.skip_stock else args.runs):
            mx.reset_peak_memory()
            t0 = time.perf_counter()
            r = generate(model, processor, prompt_text, image=[path], max_tokens=args.max_tokens,
                         temperature=0.0, min_pixels=args.min_pixels, max_pixels=args.max_pixels)
            stock.append({"wall_s": time.perf_counter() - t0, "prompt_tps": r.prompt_tps,
                          "generation_tps": r.generation_tps,
                          "generation_tokens": r.generation_tokens,
                          "peak_memory_gb": r.peak_memory})
        if stock:
            summary["stock_generate"] = {
                "wall_s_min": min(s["wall_s"] for s in stock),
                "wall_s_max": max(s["wall_s"] for s in stock),
                "generation_tps_max": max(s["generation_tps"] for s in stock),
                "prompt_tps_max": max(s["prompt_tps"] for s in stock),
                "generation_tokens": stock[0]["generation_tokens"],
                "peak_memory_gb": max(s["peak_memory_gb"] for s in stock),
            }
        res["pages"][name] = summary
        print(name, json.dumps(summary), flush=True)
    with open(args.out, "w") as f:
        json.dump(res, f, indent=1)
    if args.batch > 1:
        imgs = (args.images * args.batch)[: args.batch]
        # batch_generate forwards extra kwargs to BatchGenerator, which rejects
        # min/max_pixels, so the resize limits go on the image processor.
        # (mlx-vlm's Qwen3VLImageProcessor derives `size` from these two.)
        ip = processor.image_processor
        ip.min_pixels, ip.max_pixels = args.min_pixels, args.max_pixels
        walls = []
        for _ in range(max(1, args.runs // 2)):
            mx.reset_peak_memory()
            t0 = time.perf_counter()
            # BatchGenerator's default sampler is argmax (greedy).
            br = batch_generate(model, processor, images=imgs, prompts=[prompt_text] * len(imgs),
                                max_tokens=args.max_tokens)
            walls.append(time.perf_counter() - t0)
        res["batch_generate"] = {"pages": len(imgs), "wall_s_min": min(walls),
                                 "wall_s_max": max(walls),
                                 "s_per_page": min(walls) / len(imgs),
                                 "peak_mem_mib": mib(mx.get_peak_memory()),
                                 "stats": str(getattr(br, "stats", ""))[:400],
                                 "text_chars": [len(t) for t in getattr(br, "texts", [])]}
        if args.ref:
            same = []
            for path, text in zip(imgs, getattr(br, "texts", [])):
                ref_path = os.path.join(args.ref, os.path.basename(path).replace(".", "_"), "text.md")
                same.append(os.path.exists(ref_path) and open(ref_path).read().strip() == text.strip())
            res["batch_generate"]["identical_to_single_ref"] = same
        print("batch", json.dumps(res["batch_generate"]), flush=True)
    with open(args.out, "w") as f:
        json.dump(res, f, indent=1)


def cmd_lmstudio(args):
    """Times LM Studio's local server (127.0.0.1 only) with the documented prompt."""
    import base64
    import difflib
    import urllib.request

    res = {"pages": {}}
    for path in args.images:
        name = os.path.basename(path).replace(".", "_")
        b64 = base64.b64encode(open(path, "rb").read()).decode()
        body = json.dumps({
            "model": args.model,
            "temperature": 0,
            "max_tokens": args.max_tokens,
            "messages": [{"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}},
                {"type": "text", "text": PROMPT}]}],
        }).encode()
        runs = []
        text = ""
        for _ in range(args.runs):
            req = urllib.request.Request(f"{args.url}/chat/completions", data=body,
                                         headers={"Content-Type": "application/json"})
            t0 = time.perf_counter()
            with urllib.request.urlopen(req, timeout=600) as r:
                out = json.load(r)
            wall = time.perf_counter() - t0
            text = out["choices"][0]["message"]["content"] or ""
            u = out.get("usage", {})
            runs.append({"wall_s": wall, "prompt_tokens": u.get("prompt_tokens"),
                         "completion_tokens": u.get("completion_tokens")})
            print(name, runs[-1], flush=True)
        summary = {"wall_s_min": min(r["wall_s"] for r in runs),
                   "wall_s_max": max(r["wall_s"] for r in runs),
                   "prompt_tokens": runs[0]["prompt_tokens"],
                   "completion_tokens": runs[0]["completion_tokens"]}
        if args.ref:
            ref_path = os.path.join(args.ref, name, "text.md")
            if os.path.exists(ref_path):
                ref = open(ref_path).read()
                summary["char_similarity_to_mlx_ref"] = round(
                    difflib.SequenceMatcher(None, ref, text).ratio(), 4)
                summary["identical_to_mlx_ref"] = ref.strip() == text.strip()
        if args.save_text:
            with open(os.path.join(args.save_text, f"{name}.lmstudio.md"), "w") as f:
                f.write(text)
        res["pages"][name] = summary
        print(name, json.dumps(summary), flush=True)
    with open(args.out, "w") as f:
        json.dump(res, f, indent=1)


def cmd_sweep(args):
    """Resolution sweep: per max_pixels, image tokens, phase times, output
    length, similarity to a reference text and masked-number shapes."""
    import difflib

    model, processor, _ = load_model()
    prompt_text = render_prompt(processor)
    rows = []
    for path in args.images:
        name = os.path.basename(path).replace(".", "_")
        ref_text = None
        if args.ref and os.path.exists(os.path.join(args.ref, name, "text.md")):
            ref_text = open(os.path.join(args.ref, name, "text.md")).read()
        img = Image.open(path).convert("RGB")
        for mp in args.max_pixels_list:
            inp = preprocess(processor, prompt_text, [img], args.min_pixels, mp)
            input_ids = mx.array(inp["input_ids"])
            pv = mx.array(inp["pixel_values"])
            grid = mx.array(inp["image_grid_thw"])
            t = {}
            t0 = time.perf_counter()
            vis, _ = model.vision_tower(pv.astype(mx.bfloat16), grid)
            mx.eval(vis)
            t["vision_s"] = time.perf_counter() - t0
            feats = model.get_input_embeddings(input_ids, pv, image_grid_thw=grid,
                                               cached_image_features=vis)
            tokens, _, _ = greedy(model, input_ids, feats.inputs_embeds, feats.position_ids,
                                  feats.rope_deltas, args.max_tokens, timings=t)
            text = processor.tokenizer.decode([x for x in tokens if x not in STOP_IDS])
            row = {"image": name, "max_pixels": mp,
                   "grid_thw": [int(v) for v in inp["image_grid_thw"][0]],
                   "image_tokens": int(np.prod([int(v) for v in inp["image_grid_thw"][0]]) // 4),
                   "out_tokens": len(tokens), "stopped": tokens[-1] in STOP_IDS,
                   **{k: round(v, 3) for k, v in t.items() if k.endswith("_s")},
                   "masked_patterns": [f"{len(a)}-{len(b)}-{len(c)}digits"
                                       for a, b, c in MASK_RE.findall(text)]}
            if ref_text is not None:
                row["similarity_to_ref"] = round(difflib.SequenceMatcher(None, ref_text, text).ratio(), 4)
                row["identical_to_ref"] = ref_text.strip() == text.strip()
            if args.save_text and not args.private:
                with open(os.path.join(args.save_text, f"{name}_{mp}.md"), "w") as f:
                    f.write(text)
            rows.append(row)
            print(json.dumps(row), flush=True)
    with open(args.out, "w") as f:
        json.dump(rows, f, indent=1)


def cmd_sdpa(args):
    """Times MLX's fused attention on the ViT shape (one page, one block):
    the reference point for the engine's attention kernel."""
    n, h, d = args.patches, 12, 64
    for dt in (mx.bfloat16, mx.float16, mx.float32):
        q, k, v = (mx.random.normal((1, h, n, d)).astype(dt) for _ in range(3))
        mx.eval(q, k, v)
        ts = []
        for _ in range(args.runs):
            t0 = time.perf_counter()
            o = mx.fast.scaled_dot_product_attention(q, k, v, scale=d ** -0.5)
            mx.eval(o)
            ts.append(time.perf_counter() - t0)
        flops = 4 * n * n * d * h
        print(json.dumps({"dtype": str(dt), "patches": n, "min_s": round(min(ts), 4),
                          "max_s": round(max(ts), 4), "tflops": round(flops / min(ts) / 1e12, 2)}),
              flush=True)


def cmd_crossdecode(args):
    """Feeds the Rust engine's visual tokens into mlx-vlm's text decoder and
    compares the greedy tokens with the reference run (end-to-end check of the
    engine's vision slice against the reference decoder)."""
    model, processor, _ = load_model()
    prompt_text = render_prompt(processor)
    for path in args.images:
        name = os.path.basename(path).replace(".", "_")
        img = Image.open(path).convert("RGB")
        inp = preprocess(processor, prompt_text, [img], args.min_pixels, args.max_pixels)
        input_ids = mx.array(inp["input_ids"])
        pv = mx.array(inp["pixel_values"])
        grid = mx.array(inp["image_grid_thw"])
        vis = np.fromfile(os.path.join(args.vision_dir, f"{name}.vision.f32"), dtype="<f4")
        vis = mx.array(vis.reshape(-1, 1024)).astype(mx.bfloat16)
        feats = model.get_input_embeddings(input_ids, pv, image_grid_thw=grid,
                                           cached_image_features=vis)
        tokens, _, _ = greedy(model, input_ids, feats.inputs_embeds, feats.position_ids,
                              feats.rope_deltas, args.max_tokens)
        ref = np.fromfile(os.path.join(args.ref, name, "tokens.i32"), dtype="<i4").tolist()
        first_diff = next((i for i, (a, b) in enumerate(zip(tokens, ref)) if a != b), None)
        print(json.dumps({"image": name, "tokens": len(tokens), "ref_tokens": len(ref),
                          "identical": tokens == ref, "first_diff_at": first_diff}), flush=True)


MASK_RE = re.compile(r"(?<![\w*])(\*+)-(\*+)-(\d+)")


def cmd_asterisks(args):
    model, processor, _ = load_model()
    prompt_text = render_prompt(processor)
    for mp in args.max_pixels_list:
        img = Image.open(args.image).convert("RGB")
        inp = preprocess(processor, prompt_text, [img], args.min_pixels, mp)
        input_ids = mx.array(inp["input_ids"])
        pv = mx.array(inp["pixel_values"])
        grid = mx.array(inp["image_grid_thw"])
        feats = model.get_input_embeddings(input_ids, pv, image_grid_thw=grid)
        tokens, _, _ = greedy(model, input_ids, feats.inputs_embeds, feats.position_ids,
                              feats.rope_deltas, args.max_tokens)
        text = processor.tokenizer.decode([t for t in tokens if t not in STOP_IDS])
        shapes = [f"{len(a)}-{len(b)}-{len(c)}digits" for a, b, c in MASK_RE.findall(text)]
        # Only shapes and counts are printed; the text itself never leaves this process.
        print(json.dumps({"max_pixels": mp, "grid_thw": [int(v) for v in inp["image_grid_thw"][0]],
                          "tokens": len(tokens), "masked_patterns": shapes}), flush=True)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    lm = sub.add_parser("lmstudio")
    lm.add_argument("images", nargs="+")
    lm.add_argument("--out", required=True)
    lm.add_argument("--url", default="http://127.0.0.1:1234/v1")
    lm.add_argument("--model", default="ovisocr2-mlx")
    lm.add_argument("--runs", type=int, default=5)
    lm.add_argument("--max-tokens", type=int, default=4096)
    lm.add_argument("--ref", help="refdump/bf16 dir to compare text against")
    lm.add_argument("--save-text", help="directory for output texts (synthetic inputs only)")
    sw = sub.add_parser("sweep")
    sw.add_argument("images", nargs="+")
    sw.add_argument("--out", required=True)
    sw.add_argument("--min-pixels", type=int, default=MIN_PIXELS)
    sw.add_argument("--max-tokens", type=int, default=4096)
    sw.add_argument("--max-pixels-list", type=int, nargs="+", required=True)
    sw.add_argument("--ref", help="refdump/bf16 dir with text.md per image")
    sw.add_argument("--save-text", help="directory for output texts (synthetic inputs only)")
    sw.add_argument("--private", action="store_true", help="never write output text")
    sd = sub.add_parser("sdpa")
    sd.add_argument("--patches", type=int, default=31824)
    sd.add_argument("--runs", type=int, default=5)
    cd = sub.add_parser("crossdecode")
    cd.add_argument("images", nargs="+")
    cd.add_argument("--vision-dir", required=True)
    cd.add_argument("--ref", required=True)
    cd.add_argument("--min-pixels", type=int, default=MIN_PIXELS)
    cd.add_argument("--max-pixels", type=int, default=MAX_PIXELS)
    cd.add_argument("--max-tokens", type=int, default=4096)
    for name in ("dump", "bench", "asterisks"):
        p = sub.add_parser(name)
        p.add_argument("--min-pixels", type=int, default=MIN_PIXELS)
        p.add_argument("--max-tokens", type=int, default=4096)
        if name == "asterisks":
            p.add_argument("image")
            p.add_argument("--max-pixels-list", type=int, nargs="+", default=[MAX_PIXELS])
        else:
            p.add_argument("images", nargs="+")
            p.add_argument("--max-pixels", type=int, default=MAX_PIXELS)
            p.add_argument("--out", required=True)
        if name == "dump":
            p.add_argument("--f32", action="store_true")
        if name == "bench":
            p.add_argument("--runs", type=int, default=5)
            p.add_argument("--batch", type=int, default=0)
            p.add_argument("--skip-single", action="store_true")
            p.add_argument("--skip-stock", action="store_true",
                           help="skip the stock mlx_vlm.generate runs (manual per-phase loop only)")
            p.add_argument("--ref", help="refdump/bf16 dir to compare batch texts against")
    args = ap.parse_args()
    {"dump": cmd_dump, "bench": cmd_bench, "asterisks": cmd_asterisks,
     "lmstudio": cmd_lmstudio, "sweep": cmd_sweep, "crossdecode": cmd_crossdecode,
     "sdpa": cmd_sdpa}[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
