#!/usr/bin/env python3
# THROWAWAY ORACLE -- Python is project debt to retire. Baseline profiler for
# PaddleOCR-VL on mlx-vlm (no LM Studio), plus an LM Studio server comparison.
# Prints numbers only; never prints or stores recognised text (the timing
# page may be a private document).
#
# Modes (each timing is min of --reps runs; mean and max also printed):
#   phases   per-phase wall time for one image or a set of crops, run sequentially
#   generate end-to-end mlx_vlm.generate per image (sequential)
#   batch    mlx_vlm.batch_generate over all crops
#   lmstudio LM Studio /v1/chat/completions, sequential and N-concurrent
#
# Crops: --page JPG --boxes layout.txt groups the line boxes into blocks by
# proximity and crops them in memory (nothing written to disk).
import argparse
import base64
import io
import json
import os
import statistics
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

MODEL = os.path.expanduser("~/.lmstudio/models/mlx-community/PaddleOCR-VL-1.8-8bit")
PROMPT = "OCR:"
EOS = 2


def group_blocks(boxes, gap=40, xslack=60):
    """Union line boxes into blocks: vertically close and horizontally overlapping."""
    n = len(boxes)
    parent = list(range(n))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i in range(n):
        xi, yi, wi, hi = boxes[i]
        for j in range(i + 1, n):
            xj, yj, wj, hj = boxes[j]
            vgap = max(yi, yj) - min(yi + hi, yj + hj)
            hover = min(xi + wi, xj + wj) - max(xi, xj)
            if vgap <= gap and hover >= -xslack:
                parent[find(i)] = find(j)
    groups = {}
    for i in range(n):
        groups.setdefault(find(i), []).append(boxes[i])
    blocks = []
    for g in groups.values():
        x0 = min(b[0] for b in g)
        y0 = min(b[1] for b in g)
        x1 = max(b[0] + b[2] for b in g)
        y1 = max(b[1] + b[3] for b in g)
        blocks.append((x0, y0, x1 - x0, y1 - y0, len(g)))
    blocks.sort(key=lambda b: (b[1], b[0]))
    return blocks


def load_boxes(path):
    rows = [l.split() for l in open(path) if l.strip() and not l.startswith("#")]
    rows = [[int(v) for v in r] for r in rows]
    return rows[0], rows[1:]


def crops_from_page(page, boxes_path, mode, pad=10):
    from PIL import Image

    img = Image.open(page).convert("RGB")
    (_pw, _ph), lines = load_boxes(boxes_path)
    rects = [(x, y, w, h) for x, y, w, h in lines] if mode == "lines" else \
        [(x, y, w, h) for x, y, w, h, _ in group_blocks(lines)]
    out = []
    for x, y, w, h in rects:
        out.append(img.crop((max(0, x - pad), max(0, y - pad),
                             min(img.width, x + w + pad), min(img.height, y + h + pad))))
    return out


def stats(xs):
    return f"min {min(xs):.4f} mean {statistics.mean(xs):.4f} max {max(xs):.4f}"


def phases(model, processor, prompt, images, reps, max_new):
    import mlx.core as mx
    from mlx_vlm.models.cache import make_prompt_cache

    det = processor.tokenizer
    per_rep = []
    for _ in range(reps):
        tot = dict(pre=0.0, vis=0.0, proj=0.0, prefill=0.0, decode=0.0, detok=0.0,
                   ntok=0, nimg_tok=0, nprompt=0, npatch=0)
        for im in images:
            t = time.perf_counter()
            if isinstance(im, str):
                from mlx_vlm.utils import load_image
                im = load_image(im)
            inp = processor(images=[im], text=[prompt], return_tensors="np")
            ids = mx.array(inp["input_ids"])
            grid = mx.array(inp["image_grid_thw"])
            pv = mx.array(inp["pixel_values"], dtype=mx.bfloat16)
            mx.eval(ids, grid, pv)
            t1 = time.perf_counter()
            tot["pre"] += t1 - t
            vis = model.visual
            hs = mx.expand_dims(pv, 0) if pv.ndim == 4 else pv
            hs = vis._pack_batch_as_sequence(hs, grid)
            h = vis.embeddings(hs, grid)
            rot = vis.rot_pos_emb(grid)
            cu = vis._build_cu_seqlens(grid)
            for layer in vis.layers:
                h = layer(h, cu_seqlens=cu, rotary_pos_emb=rot)
            h = vis.post_layernorm(h)
            mx.eval(h)
            t2 = time.perf_counter()
            tot["vis"] += t2 - t1
            feats = vis.projector(h, grid)
            mx.eval(feats)
            t3 = time.perf_counter()
            tot["proj"] += t3 - t2
            emb = model.language_model.model.embed_tokens(ids)
            emb = model.merge_input_ids_with_image_features(
                model.config.image_token_id, feats, emb, ids)
            pos, deltas = model.language_model.get_rope_index(ids, grid, None, None)
            model.language_model._position_ids = pos
            model.language_model._rope_deltas = deltas
            cache = make_prompt_cache(model.language_model)
            out = model.language_model(ids, inputs_embeds=emb, cache=cache)
            tok = mx.argmax(out.logits[:, -1, :], axis=-1)
            mx.eval(tok)
            t4 = time.perf_counter()
            tot["prefill"] += t4 - t3
            toks = []
            tok = int(tok.item())
            while tok != EOS and len(toks) < max_new:
                toks.append(tok)
                out = model.language_model(mx.array([[tok]]), cache=cache)
                tok = int(mx.argmax(out.logits[:, -1, :], axis=-1).item())
            t5 = time.perf_counter()
            tot["decode"] += t5 - t4
            _ = det.decode(toks, skip_special_tokens=True)
            t6 = time.perf_counter()
            tot["detok"] += t6 - t5
            tot["ntok"] += len(toks)
            tot["nprompt"] += ids.shape[1]
            tot["nimg_tok"] += int(grid[0].prod().item()) // 4
            tot["npatch"] += int(grid[0].prod().item())
        per_rep.append(tot)
    keys = ["pre", "vis", "proj", "prefill", "decode", "detok"]
    for k in keys:
        print(f"  {k:8s} {stats([r[k] for r in per_rep])}")
    totals = [sum(r[k] for k in keys) for r in per_rep]
    print(f"  total    {stats(totals)}")
    r = per_rep[0]
    best_dec = min(x["decode"] for x in per_rep)
    best_pref = min(x["prefill"] for x in per_rep)
    print(f"  images {len(images)} patches {r['npatch']} image_tokens {r['nimg_tok']} "
          f"prompt_tokens {r['nprompt']} new_tokens {r['ntok']}")
    print(f"  decode tok/s {r['ntok'] / best_dec:.1f}  ms/token {1000 * best_dec / max(1, r['ntok']):.2f}  "
          f"prefill tok/s {r['nprompt'] / best_pref:.0f}")


def generate_mode(model, processor, prompt, images, reps, max_new):
    from mlx_vlm import generate

    times = []
    for _ in range(reps):
        t = time.perf_counter()
        for im in images:
            generate(model, processor, prompt, image=[im], max_tokens=max_new,
                     temperature=0.0, verbose=False)
        times.append(time.perf_counter() - t)
    print(f"  generate total {stats(times)}")


def batch_mode(model, processor, prompt, images, reps, max_new):
    from mlx_vlm import batch_generate

    times = []
    for _ in range(reps):
        t = time.perf_counter()
        batch_generate(model, processor, images=images, prompts=[prompt] * len(images),
                       max_tokens=max_new, temperature=0.0)
        times.append(time.perf_counter() - t)
    print(f"  batch_generate total {stats(times)}")


def lmstudio(images, reps, concurrency, max_new):
    def b64(im):
        buf = io.BytesIO()
        im.save(buf, format="JPEG", quality=95)
        return base64.b64encode(buf.getvalue()).decode()

    payloads = []
    for im in images:
        body = {"model": "paddleocr-vl-1.8", "temperature": 0, "max_tokens": max_new,
                "messages": [{"role": "user", "content": [
                    {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + b64(im)}},
                    {"type": "text", "text": PROMPT}]}]}
        payloads.append(json.dumps(body).encode())

    def call(p):
        req = urllib.request.Request("http://127.0.0.1:1234/v1/chat/completions", data=p,
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=600) as r:
            j = json.loads(r.read())
        return j.get("usage", {})

    call(payloads[0])  # warm
    seq, conc, ntok = [], [], 0
    for _ in range(reps):
        t = time.perf_counter()
        ntok = 0
        for p in payloads:
            ntok += call(p).get("completion_tokens", 0)
        seq.append(time.perf_counter() - t)
        t = time.perf_counter()
        with ThreadPoolExecutor(concurrency) as ex:
            list(ex.map(call, payloads))
        conc.append(time.perf_counter() - t)
    print(f"  lmstudio sequential {stats(seq)}  completion_tokens {ntok}")
    print(f"  lmstudio concurrent({concurrency}) {stats(conc)}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["phases", "generate", "batch", "lmstudio"])
    ap.add_argument("--image", action="append", default=[])
    ap.add_argument("--page")
    ap.add_argument("--boxes")
    ap.add_argument("--crops", choices=["blocks", "lines"], default="blocks")
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--max-new", type=int, default=512)
    ap.add_argument("--concurrency", type=int, default=4)
    args = ap.parse_args()

    from PIL import Image
    images = [Image.open(p).convert("RGB") for p in args.image]
    if args.page and args.boxes:
        images += crops_from_page(args.page, args.boxes, args.crops)
    elif args.page:
        images.append(Image.open(args.page).convert("RGB"))
    sizes = [im.size for im in images]
    print(f"{args.mode}: {len(images)} images, sizes(w,h) {sizes}")

    if args.mode == "lmstudio":
        lmstudio(images, args.reps, args.concurrency, args.max_new)
        return

    import mlx.core as mx
    from mlx_vlm import load
    from mlx_vlm.prompt_utils import apply_chat_template

    t = time.perf_counter()
    model, processor = load(MODEL)
    mx.eval(model.parameters())
    print(f"  load {time.perf_counter() - t:.3f} s  active_mem {mx.get_active_memory() / 2**20:.0f} MiB")
    prompt = apply_chat_template(processor, model.config, PROMPT, num_images=1)
    mx.reset_peak_memory()
    # warm-up (kernel compilation)
    phases(model, processor, prompt, images[:1], 1, 8) if args.mode == "phases" else None
    mx.reset_peak_memory()
    if args.mode == "phases":
        phases(model, processor, prompt, images, args.reps, args.max_new)
    elif args.mode == "generate":
        generate_mode(model, processor, prompt, images, args.reps, args.max_new)
    else:
        batch_mode(model, processor, prompt, images, args.reps, args.max_new)
    print(f"  peak_mem {mx.get_peak_memory() / 2**20:.0f} MiB")


if __name__ == "__main__":
    sys.exit(main())
