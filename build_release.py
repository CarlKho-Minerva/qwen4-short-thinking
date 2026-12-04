#!/usr/bin/env python3
"""build_release.py - write a complete edited checkpoint from an original one (2026-12-04).

Runs on the GPU box. Copies every non-weight file, rewrites only the safetensors shards that hold an edited tensor,
and hard-links the untouched shards, so a 114 GB build costs only the edited shards' bytes. Edit math is edit_ext's
apply_rank_k (fp32 on the GPU, one rounding to BF16 at the end). Afterwards it re-reads every edited tensor from the
new files and checks it against a fresh recomputation, and checks every untouched tensor is byte-identical by hash
of its shard. Exit 0 only if all of that holds.

The spec is the same dict sweep.py builds:
    {"components": [{"name", "per_tensor": {name: (B, s)}} | {"name", "B", "s", "tensors": [...]}], "note": str}

usage: build_release.py <src_model_dir> <spec.pt> <out_dir>
"""
import hashlib
import json
import os
import shutil
import sys
import time

import torch
from safetensors import safe_open
from safetensors.torch import save_file

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from edit_ext import apply_rank_k  # noqa: E402


def edited(name, W, comps, dev):
    hit = False
    for c in comps:
        if "per_tensor" in c and name in c["per_tensor"]:
            B, s = c["per_tensor"][name]
            W, hit = apply_rank_k(W.to(dev), B, s), True
        elif "tensors" in c and name in c["tensors"]:
            W, hit = apply_rank_k(W.to(dev), c["B"], c["s"]), True
    return W.cpu() if hit else None


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    src, spec_path, out = sys.argv[1], sys.argv[2], sys.argv[3]
    spec = torch.load(spec_path, map_location="cpu", weights_only=False)
    comps = spec["components"]
    wm = json.load(open(os.path.join(src, "model.safetensors.index.json")))["weight_map"]
    targets = set()
    for c in comps:
        targets |= set(c["per_tensor"]) if "per_tensor" in c else set(c["tensors"])
    missing = targets - set(wm)
    if missing:
        sys.exit(f"spec names tensors the checkpoint does not have: {sorted(missing)[:5]}")
    os.makedirs(out, exist_ok=True)
    for fn in os.listdir(src):
        p = os.path.join(src, fn)
        if os.path.isdir(p) or fn.endswith(".safetensors"):
            if os.path.isdir(p) and not fn.startswith("."):
                shutil.copytree(p, os.path.join(out, fn), dirs_exist_ok=True)
            continue
        shutil.copy2(p, os.path.join(out, fn))
    dev = torch.device("cuda")
    shards = sorted(set(wm.values()))
    t0 = time.time()
    n_edit = 0
    for shard in shards:
        sp, dp = os.path.join(src, shard), os.path.join(out, shard)
        names = [n for n, s in wm.items() if s == shard]
        if not any(n in targets for n in names):
            if os.path.exists(dp):
                os.remove(dp)
            os.link(sp, dp)
            continue
        tensors = {}
        with safe_open(sp, framework="pt", device="cpu") as f:
            meta = f.metadata()
            for n in f.keys():
                W = f.get_tensor(n)
                e = edited(n, W, comps, dev) if n in targets else None
                tensors[n] = (e if e is not None else W).contiguous()
                n_edit += e is not None
        save_file(tensors, dp, metadata=meta)
        print(f"rewrote {shard}: {sum(n in targets for n in names)} edited tensors ({time.time() - t0:.0f} s)",
              flush=True)
    # verification: every edited tensor equals a fresh recomputation; untouched shards are the same inode/bytes
    bad = 0
    for shard in shards:
        sp, dp = os.path.join(src, shard), os.path.join(out, shard)
        if os.path.samefile(sp, dp):
            continue
        with safe_open(sp, framework="pt", device="cpu") as fs, safe_open(dp, framework="pt", device="cpu") as fd:
            assert set(fs.keys()) == set(fd.keys()), f"{shard}: tensor set changed"
            for n in fs.keys():
                a, b = fs.get_tensor(n), fd.get_tensor(n)
                if n in targets:
                    want = edited(n, a, comps, dev)
                    ok = torch.equal(want, b)
                else:
                    ok = torch.equal(a, b)
                bad += not ok
                if not ok:
                    print(f"MISMATCH {n} in {shard}", flush=True)
    summary = {"edited_tensors": n_edit, "expected": len(targets), "mismatches": bad,
               "components": [c["name"] for c in comps], "note": spec.get("note", ""),
               "seconds": round(time.time() - t0)}
    with open(os.path.join(out, "EDIT_SUMMARY.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary), flush=True)
    return 0 if bad == 0 and n_edit == len(targets) else 1


if __name__ == "__main__":
    sys.exit(main())
