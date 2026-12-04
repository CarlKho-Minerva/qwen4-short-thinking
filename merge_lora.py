#!/usr/bin/env python3
"""merge_lora.py - fold a PEFT LoRA adapter from sft.py into a full Qwen4 checkpoint (2026-12-04).

Hard-links every shard with no adapted tensor, rewrites the others with W' = W + scale * (B @ A) in fp32 and one
rounding to BF16, copies the non-weight files, and verifies every rewritten tensor against a fresh recomputation.
Optionally applies an edit spec (the OpenUncensored refusal edit) afterwards, so the release is base + adapter + edit.

usage: merge_lora.py <src_model_dir> <adapter_dir> <out_dir> [--scale 1.5] [--spec spec.pt]
"""
import json
import os
import re
import shutil
import sys

import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from edit_ext import apply_rank_k  # noqa: E402


def lora_pairs(adapter_dir):
    cfg = json.load(open(os.path.join(adapter_dir, "adapter_config.json")))
    scale = cfg["lora_alpha"] / cfg["r"]
    sd = load_file(os.path.join(adapter_dir, "adapter_model.safetensors"))
    pairs = {}
    for k, v in sd.items():
        m = re.match(r"(?:base_model\.model\.)?(.*)\.lora_([AB])\.weight$", k)
        if not m:
            raise SystemExit(f"unexpected adapter tensor {k}")
        pairs.setdefault(m.group(1) + ".weight", {})[m.group(2)] = v
    return {n: (p["A"], p["B"], scale) for n, p in pairs.items()}


def merged(name, W, lora, comps, dev):
    hit = False
    if name in lora:
        A, B, scale = lora[name]
        W = (W.to(dev).float() + scale * (B.to(dev).float() @ A.to(dev).float())).to(torch.bfloat16)
        hit = True
    for c in comps:
        if "per_tensor" in c and name in c["per_tensor"]:
            Bm, s = c["per_tensor"][name]
            W, hit = apply_rank_k(W.to(dev), Bm, s), True
        elif "tensors" in c and name in c["tensors"]:
            W, hit = apply_rank_k(W.to(dev), c["B"], c["s"]), True
    return W.cpu() if hit else None


def main():
    src, adapter, out = sys.argv[1], sys.argv[2], sys.argv[3]
    comps = []
    if "--spec" in sys.argv:
        comps = torch.load(sys.argv[sys.argv.index("--spec") + 1], weights_only=False)["components"]
    lora = lora_pairs(adapter)
    mult = float(sys.argv[sys.argv.index("--scale") + 1]) if "--scale" in sys.argv else 1.0
    if mult != 1.0:  # adapter strength chosen on the dev set (2026-12-04: 1.5x beat 1.0x and 2.0x)
        lora = {n: (A, B, sc * mult) for n, (A, B, sc) in lora.items()}
    wm = json.load(open(os.path.join(src, "model.safetensors.index.json")))["weight_map"]
    missing = set(lora) - set(wm)
    if missing:
        raise SystemExit(f"adapter names tensors the checkpoint lacks, e.g. {sorted(missing)[:3]}")
    targets = set(lora)
    for c in comps:
        targets |= set(c["per_tensor"]) if "per_tensor" in c else set(c["tensors"])
    os.makedirs(out, exist_ok=True)
    for fn in os.listdir(src):
        p = os.path.join(src, fn)
        if os.path.isfile(p) and not fn.endswith(".safetensors"):
            shutil.copy2(p, os.path.join(out, fn))
        elif os.path.isdir(p) and not fn.startswith("."):
            shutil.copytree(p, os.path.join(out, fn), dirs_exist_ok=True)
    dev = torch.device("cuda")
    n_edit, bad = 0, 0
    for shard in sorted(set(wm.values())):
        sp, dp = os.path.join(src, shard), os.path.join(out, shard)
        names = [n for n, s in wm.items() if s == shard]
        if os.path.exists(dp):
            os.remove(dp)
        if not any(n in targets for n in names):
            os.link(sp, dp)
            continue
        tensors = {}
        with safe_open(sp, framework="pt", device="cpu") as f:
            meta = f.metadata()
            for n in f.keys():
                W = f.get_tensor(n)
                e = merged(n, W, lora, comps, dev) if n in targets else None
                tensors[n] = (e if e is not None else W).contiguous()
                n_edit += e is not None
        save_file(tensors, dp, metadata=meta)
        with safe_open(dp, framework="pt", device="cpu") as fd, safe_open(sp, framework="pt", device="cpu") as fs:
            for n in fs.keys():
                want = merged(n, fs.get_tensor(n), lora, comps, dev) if n in targets else fs.get_tensor(n)
                bad += not torch.equal(want, fd.get_tensor(n))
        print(f"rewrote {shard}", flush=True)
    summary = {"adapted_or_edited": n_edit, "expected": len(targets), "mismatches": bad,
               "adapter": os.path.abspath(adapter), "adapter_scale": mult, "components": [c["name"] for c in comps]}
    json.dump(summary, open(os.path.join(out, "MERGE_SUMMARY.json"), "w"), indent=2)
    print(json.dumps(summary), flush=True)
    return 0 if bad == 0 and n_edit == len(targets) else 1


if __name__ == "__main__":
    sys.exit(main())
