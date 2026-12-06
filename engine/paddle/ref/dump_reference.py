#!/usr/bin/env python3
# THROWAWAY ORACLE -- Python is project debt to retire. This script exists only
# to produce reference tensors from mlx-vlm for the Rust engine's parity tests.
# Delete it once the Rust engine is the reference.
#
# For each input image it dumps, as little-endian f32 plus one JSON index:
#   pixel_values   [N, 3, 14, 14]  model input after resize/normalise (bf16-rounded, as the model sees it)
#   vis_embed      [N, 1152]       patch embedding + interpolated position embedding
#   vis_layer0     [N, 1152]       output of vision encoder layer 0
#   vision_out     [N, 1152]       vision encoder output after post_layernorm (projector input)
#   projector_out  [N/4, 1024]     projector output = image-token embeddings
#   logits0        [vocab]         logits at the last prompt position (first decode step)
# plus input_ids, grid, the greedy token sequence and decoded text.
#
# --torch-interp (default on) patches mlx-vlm's position-embedding bilinear
# interpolation to PyTorch semantics (align_corners=False with the source
# coordinate clamped at 0), which is what the original model was trained with.
# Unpatched mlx-vlm extrapolates the first row/column when upsampling the
# 27x27 grid. Both variants' greedy text is recorded.
#
# Usage (needs the GPU, so outside any sandbox):
#   venv/bin/python dump_reference.py --out DIR IMAGE...
import argparse
import json
import os
import sys
import time

import mlx.core as mx
import numpy as np

MODEL = os.path.expanduser("~/.lmstudio/models/mlx-community/PaddleOCR-VL-1.8-8bit")
PROMPT = "OCR:"
MAX_NEW = 512
EOS = 2


def torch_bilinear(image, new_height, new_width, align_corners=False):
    """PyTorch F.interpolate(mode='bilinear', align_corners=False) on (H, W, C)."""
    assert not align_corners
    h_in, w_in = image.shape[0], image.shape[1]

    def coords(n_out, n_in):
        scale = n_in / n_out
        pos = (mx.arange(n_out).astype(mx.float32) + 0.5) * scale - 0.5
        pos = mx.maximum(pos, 0.0)
        lo = mx.floor(pos).astype(mx.int32)
        lo = mx.minimum(lo, n_in - 1)
        hi = mx.minimum(lo + 1, n_in - 1)
        lam = pos - lo.astype(mx.float32)
        return lo, hi, lam

    r0, r1, rl = coords(new_height, h_in)
    c0, c1, cl = coords(new_width, w_in)
    img = image.astype(mx.float32)
    top = img[r0]
    bot = img[r1]
    rl = rl.reshape(-1, 1, 1)
    cl = cl.reshape(1, -1, 1)
    tl, tr = top[:, c0], top[:, c1]
    bl, br = bot[:, c0], bot[:, c1]
    t = tl * (1 - cl) + tr * cl
    b = bl * (1 - cl) + br * cl
    return t * (1 - rl) + b * rl


def f32(a):
    return np.array(a.astype(mx.float32)).astype("<f4")


def save(outdir, name, stem, arr, index):
    fn = f"{name}.{stem}.f32"
    arr = np.ascontiguousarray(arr, dtype="<f4")
    arr.tofile(os.path.join(outdir, fn))
    index[stem] = {"file": fn, "shape": list(arr.shape), "dtype": "f32le"}


def build_prompt(processor, config):
    from mlx_vlm.prompt_utils import apply_chat_template

    return apply_chat_template(processor, config, PROMPT, num_images=1)


def run_vision_stages(model, pixel_values, grid):
    vis = model.visual
    hs = pixel_values
    if hs.ndim == 4:
        hs = mx.expand_dims(hs, 0)
    hs = vis._pack_batch_as_sequence(hs, grid)
    emb = vis.embeddings(hs, grid)
    rot = vis.rot_pos_emb(grid)
    cu = vis._build_cu_seqlens(grid)
    h = emb
    layer0 = None
    for i, layer in enumerate(vis.layers):
        h = layer(h, cu_seqlens=cu, rotary_pos_emb=rot)
        if i == 0:
            layer0 = h
    pre = vis.post_layernorm(h)
    proj = vis.projector(pre, grid)
    mx.eval(emb, layer0, pre, proj)
    return emb, layer0, pre, proj


def greedy(model, input_ids, pixel_values, grid, max_new=MAX_NEW):
    from mlx_vlm.models.cache import make_prompt_cache

    cache = make_prompt_cache(model.language_model)
    out = model(input_ids, pixel_values=pixel_values, cache=cache, image_grid_thw=grid)
    logits = out.logits[:, -1, :]
    mx.eval(logits)
    logits0 = logits
    toks = []
    tok = int(mx.argmax(logits, axis=-1).item())
    while True:
        if tok == EOS or len(toks) >= max_new:
            break
        toks.append(tok)
        out = model.language_model(mx.array([[tok]]), cache=cache)
        logits = out.logits[:, -1, :]
        tok = int(mx.argmax(logits, axis=-1).item())
    return logits0, toks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--no-torch-interp", action="store_true")
    ap.add_argument("--check-generate", action="store_true",
                    help="also run mlx_vlm.generate and compare its text")
    ap.add_argument("images", nargs="+")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    from mlx_vlm import load
    from mlx_vlm.utils import load_image
    import mlx_vlm.models.paddleocr_vl.vision as pv_vision

    orig_bilinear = pv_vision.bilinear_interpolate
    t0 = time.perf_counter()
    model, processor = load(MODEL)
    load_s = time.perf_counter() - t0
    ip = processor.image_processor
    prompt = build_prompt(processor, model.config)

    meta = {
        "model": MODEL,
        "mlx_version": mx.__version__,
        "prompt_text": prompt,
        "image_processor": {"min_pixels": ip.min_pixels, "max_pixels": ip.max_pixels,
                            "patch_size": ip.patch_size, "merge_size": ip.merge_size,
                            "resample": int(ip.resample)},
        "torch_interp": not args.no_torch_interp,
        "load_seconds": load_s,
        "inputs": [],
    }
    for path in args.images:
        name = os.path.splitext(os.path.basename(path))[0]
        img = load_image(path)
        inputs = processor(images=[img], text=[prompt], return_tensors="np")
        input_ids = mx.array(inputs["input_ids"])
        grid = mx.array(inputs["image_grid_thw"])
        pixel_values = mx.array(inputs["pixel_values"], dtype=mx.bfloat16)
        entry = {
            "name": name, "image": os.path.abspath(path),
            "orig_hw": [img.height, img.width],
            "grid_thw": [int(x) for x in np.array(grid)[0]],
            "input_ids": [int(x) for x in np.array(input_ids)[0]],
        }
        idx = {}
        pv_vision.bilinear_interpolate = orig_bilinear if args.no_torch_interp else torch_bilinear
        save(args.out, name, "pixel_values", f32(pixel_values[0]), idx)
        emb, l0, pre, proj = run_vision_stages(model, pixel_values, grid)
        save(args.out, name, "vis_embed", f32(emb), idx)
        save(args.out, name, "vis_layer0", f32(l0), idx)
        save(args.out, name, "vision_out", f32(pre), idx)
        save(args.out, name, "projector_out", f32(proj), idx)
        logits0, toks = greedy(model, input_ids, pixel_values, grid)
        save(args.out, name, "logits0", f32(logits0[0]), idx)
        entry["tensors"] = idx
        entry["tokens"] = toks
        entry["text"] = processor.tokenizer.decode(toks, skip_special_tokens=True)
        # The other interpolation variant: greedy text only.
        pv_vision.bilinear_interpolate = torch_bilinear if args.no_torch_interp else orig_bilinear
        _, toks_alt = greedy(model, input_ids, pixel_values, grid)
        entry["tokens_other_interp"] = toks_alt
        pv_vision.bilinear_interpolate = orig_bilinear if args.no_torch_interp else torch_bilinear
        if args.check_generate:
            from mlx_vlm import generate
            pv_vision.bilinear_interpolate = orig_bilinear
            res = generate(model, processor, prompt, image=[path], max_tokens=MAX_NEW,
                           temperature=0.0, verbose=False)
            entry["generate_text_unpatched"] = res.text
        meta["inputs"].append(entry)
        print(f"{name}: grid={entry['grid_thw']} prompt_len={len(entry['input_ids'])} "
              f"new={len(toks)} same_other_interp={toks == toks_alt}\n  {entry['text']!r}",
              file=sys.stderr)
    with open(os.path.join(args.out, "index.json"), "w") as f:
        json.dump(meta, f, indent=1)


if __name__ == "__main__":
    main()
