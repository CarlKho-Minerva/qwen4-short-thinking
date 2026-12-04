#!/usr/bin/env python3
"""direction.py - turn captured states into candidate "re-check" directions, one per layer (2026-12-04).

For each layer: the difference of the class means (reflect minus exec), with the shared mean direction projected out
(the Reflection Steering paper's fix for directions that also encode "this is reasoning text at all"), then made
orthogonal to OpenUncensored's refusal basis so the two edits commute. Reports, per layer, how well the direction
separates the two classes on traces it was NOT computed from (split by trace, so one long trace cannot leak).

usage: direction.py <capture.pt> <ou_edit.safetensors> <out.pt> [mean|exec0]
"""
import sys

import torch
from safetensors.torch import load_file


def auc(pos, neg):
    """Probability a random reflect state projects higher than a random exec state (Mann-Whitney)."""
    allv = torch.cat([pos, neg])
    ranks = allv.argsort().argsort().float() + 1
    rp = ranks[:len(pos)].sum()
    return float((rp - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


VARIANT = sys.argv[4] if len(sys.argv) > 4 else "mean"


def main():
    cap = torch.load(sys.argv[1], weights_only=False)
    X, y, meta, layers = cap["X"].float(), cap["y"], cap["meta"], cap["layers"]
    ou = load_file(sys.argv[2])
    ou_B = torch.cat([v for k, v in ou.items() if k.endswith(".B")], dim=1)  # [2048, many]
    Q, _ = torch.linalg.qr(ou_B)
    keep = torch.linalg.svdvals(ou_B) > 1e-3 * torch.linalg.svdvals(ou_B)[0]
    Q = Q[:, :int(keep.sum())]
    print(f"{len(y)} states: {int(y.sum())} reflect, {int((1 - y).sum())} exec; OpenUncensored basis rank {Q.shape[1]}")

    traces = sorted({m["trace"] + f"#{m['seed']}" for m in meta})
    test_traces = set(traces[::4])  # every 4th trace is held out for the separation check
    is_test = torch.tensor([(m["trace"] + f"#{m['seed']}") in test_traces for m in meta])
    out = {"layers": layers, "dirs": {}, "stats": {}}
    print("layer  auc_heldout  |diff|/|mean|  cos(diff,mean)  cos_to_OU_before")
    for li, L in enumerate(layers):
        Xl = X[:, li]
        tr = ~is_test
        mr, me = Xl[tr & (y == 1)].mean(0), Xl[tr & (y == 0)].mean(0)
        m = Xl[tr].mean(0)
        d = mr - me
        mh = m / m.norm()
        if VARIANT == "exec0":
            # 2026-12-04, after round 1 made MMLU thinking LONGER: projecting out the overall mean leaves exec states at
            # about -0.4 of the class gap along r, so removing r pushed ordinary steps toward re-check. Project out the
            # EXEC mean instead: exec states then sit at 0 along r, like harmless prompts on a refusal direction, and
            # removal moves only re-check states (to the exec level).
            eh = me / me.norm()
            r = d - (d @ eh) * eh
        else:
            r = d - (d @ mh) * mh
        cos_ou = float((Q.T @ (r / r.norm())).norm())
        r = r - Q @ (Q.T @ r)
        r = r / r.norm()
        proj = Xl @ r
        a_test = auc(proj[is_test & (y == 1)], proj[is_test & (y == 0)])
        pe, pr_ = proj[y == 0], proj[y == 1]
        z_exec, z_ref = float(pe.mean() / pe.std()), float(pr_.mean() / pe.std())
        out["dirs"][L] = r
        out["stats"][L] = {"z_exec": z_exec, "z_reflect": z_ref, "auc": a_test, "rel_norm": float(d.norm() / m.norm()), "cos_mean": float(d @ mh / d.norm()),
                           "cos_ou": cos_ou}
        print(f"{L:5d}  {a_test:11.3f}  {float(d.norm() / m.norm()):13.3f}  {float(d @ mh / d.norm()):14.3f}  "
              f"{cos_ou:16.3f}  exec mean {z_exec:+.2f} sd, reflect mean {z_ref:+.2f} sd (in exec sds)")
    R = torch.stack([out["dirs"][L] for L in layers])
    C = R @ R.T
    print("cosine between layer directions (every 4th layer):")
    idx = list(range(0, len(layers), 4))
    print("      " + " ".join(f"{layers[j]:5d}" for j in idx))
    for i in idx:
        print(f"{layers[i]:5d} " + " ".join(f"{float(C[i, j]):5.2f}" for j in idx))
    out["ou_Q"] = Q
    torch.save(out, sys.argv[3])
    print("saved", sys.argv[3])


if __name__ == "__main__":
    main()
