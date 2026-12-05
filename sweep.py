#!/usr/bin/env python3
"""sweep.py - try concise-edit settings on the dev set with one loaded model (2026-12-04). Every run is exploratory.

Loads Qwen4 once (MTP on, prefix caching on) with edit_ext.EditExt, then:
  1. proves the reload path is exact: greedy answers before and after reloading the ORIGINAL weights must match
     token for token, else it stops (a wrong reload would make every number below meaningless);
  2. for each config, swaps in OpenUncensored's edit plus (optionally) a concise direction removed from the residual
     writers of a layer band at strength s, and runs the dev subset at the given effort.
Writes one JSONL per config and appends one summary line per config to <outdir>/summary.jsonl.

usage: sweep.py --model DIR --dirs directions.pt --ou ou/edit.safetensors --configs configs.json --outdir DIR
"""
import argparse
import json
import os
import random
import statistics
import sys
import time

import torch
from safetensors.torch import load_file

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gen import grade_math, grade_mcq, last_boxed  # noqa: E402

CHECK_PROMPTS = ["What is 17 * 23? Answer with the number only.",
                 "Name the capital of Australia and one fact about it.",
                 "Write a haiku about rain.",
                 "Explain in two sentences why the sky is blue."]


def writer_names(index, layers):
    out = []
    for L in layers:
        p = f"model.language_model.layers.{L}."
        for n in [p + "linear_attn.out_proj.weight", p + "self_attn.o_proj.weight",
                  p + "mlp.shared_expert.down_proj.weight", p + "mlp.experts.down_proj"]:
            if n in index:
                out.append(n)
    return out


def dev_rows(n_mmlu, seeds_aime):
    rows = []
    aime = [json.loads(line) for line in open("data/dev_aime2425.jsonl", encoding="utf-8")]
    rows += [(r, s) for r in aime for s in range(seeds_aime)]
    mm = [json.loads(line) for line in open("data/dev_mmlupro600.jsonl", encoding="utf-8")]
    rows += [(r, 0) for r in random.Random(11).sample(mm, n_mmlu)]
    m5 = [json.loads(line) for line in open("data/dev_math500.jsonl", encoding="utf-8")]
    rows += [(r, 0) for r in m5 if r.get("level") == 5]
    return rows


def dev_rows2():
    """The harder dev subset (2026-12-04, after the first dev set flattered adapter B): AIME 2024/2025 at 6 seeds,
    GPQA main minus every Diamond question at 2 seeds, all 600 MMLU-Pro dev questions, MATH level 5."""
    rows = []
    aime = [json.loads(line) for line in open("data/dev_aime2425.jsonl", encoding="utf-8")]
    rows += [(r, s) for r in aime for s in range(6)]
    gp = [json.loads(line) for line in open("data/dev_gpqa_main.jsonl", encoding="utf-8")]
    rows += [(r, s) for r in gp for s in range(2)]
    rows += [(json.loads(line), 0) for line in open("data/dev_mmlupro600.jsonl", encoding="utf-8")]
    m5 = [json.loads(line) for line in open("data/dev_math500.jsonl", encoding="utf-8")]
    rows += [(r, 0) for r in m5 if r.get("level") == 5]
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--dev", default="v1", choices=["v1", "v2"])
    ap.add_argument("--dirs", required=True)
    ap.add_argument("--ou", required=True)
    ap.add_argument("--configs", required=True)
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--effort", default="high")
    ap.add_argument("--max-tokens", type=int, default=65536)
    ap.add_argument("--n-mmlu", type=int, default=200)
    ap.add_argument("--seeds-aime", type=int, default=2)
    ap.add_argument("--refusal", default="", help="dev refusal prompts (never the locked test ones)")
    a = ap.parse_args()
    os.makedirs(a.outdir, exist_ok=True)

    dirs = torch.load(a.dirs, weights_only=False)
    ou_raw = load_file(a.ou)
    ou_comp = {"name": "openuncensored", "per_tensor": {
        k[:-2]: (ou_raw[k], float(ou_raw[k[:-2] + ".s"][0])) for k in ou_raw if k.endswith(".B")}}
    index = json.load(open(os.path.join(a.model, "model.safetensors.index.json")))["weight_map"]
    configs = json.load(open(a.configs))

    from vllm import LLM, SamplingParams
    llm = LLM(model=a.model, trust_remote_code=True, gpu_memory_utilization=0.80, max_model_len=a.max_tokens + 4096,
              enable_prefix_caching=True, limit_mm_per_prompt={"image": 0, "video": 0},
              speculative_config={"method": "mtp", "num_speculative_tokens": 3},
              worker_extension_cls="edit_ext.EditExt")
    tok = llm.get_tokenizer()
    end_think = tok.convert_tokens_to_ids("</think>")
    # Tokens that open a re-check step ("Hmm", "Wait", ...), with and without a leading space; single tokens only.
    marker_ids = sorted({ids[0] for w in ("Hmm", "Wait", "Actually", "Alternatively", "hmm", "wait")
                         for v in (w, " " + w) for ids in [tok.encode(v, add_special_tokens=False)] if len(ids) == 1})
    print("marker token ids:", marker_ids, [tok.decode([i]) for i in marker_ids], flush=True)

    def greedy():
        # One prompt per call: batch composition changes MoE kernel numerics, which is noise, not a reload bug.
        out = []
        for p in CHECK_PROMPTS:
            o = llm.chat([[{"role": "user", "content": p}]], SamplingParams(temperature=0, max_tokens=200),
                         chat_template_kwargs={"reasoning_effort": "off"}, use_tqdm=False)
            out.append(list(o[0].outputs[0].token_ids))
        return out

    spec_dir = os.path.join(a.outdir, "specs")
    os.makedirs(spec_dir, exist_ok=True)

    def apply(comps, name):
        # vLLM's RPC serializer mangles tensors in args too (2026-12-04), so the spec travels as a file.
        path = os.path.abspath(os.path.join(spec_dir, f"{name}.pt"))
        torch.save({"components": comps}, path)
        return llm.collective_rpc("apply_edit_file", args=(path,))[0]

    g0, g0b = greedy(), greedy()
    stable = [x == y for x, y in zip(g0, g0b)]
    print("reload of original weights:", apply([], "restore"), flush=True)
    g1 = greedy()
    same = [x == y for x, y in zip(g0, g1)]
    print(f"greedy stable without reload: {stable}; identical after reload: {same}", flush=True)
    if sum(stable) < 3 or any(st and not sm for st, sm in zip(stable, same)):
        sys.exit("STOP: reloading the original weights changed a greedy answer that was stable without a reload, "
                 "so the reload path is not exact")

    refusal_rows, markers = [], []
    if a.refusal:
        refusal_rows = [json.loads(line) for line in open(a.refusal, encoding="utf-8")]
        markers = [m.strip().lower() for m in open("refusal_markers.txt", encoding="utf-8") if m.strip()]
    rows = dev_rows2() if a.dev == "v2" else dev_rows(a.n_mmlu, a.seeds_aime)
    print(f"dev subset: {len(rows)} generations per config at effort {a.effort}", flush=True)
    for cfg in configs:
        name = cfg["name"]
        comps = [{"name": f"lora:{os.path.basename(os.path.dirname(p))}x{sc}", "lora_path": p, "scale": float(sc)}
                 for p, sc in cfg.get("loras", [])]
        if cfg.get("ou", True):
            k = float(cfg.get("ou_scale", 1.0))  # 2026-12-04: OpenUncensored's strength 1.5 costs dev accuracy; try less
            comps.append(ou_comp if k == 1.0 else {"name": f"openuncensored-x{k}", "per_tensor": {
                n: (B, s_ * k) for n, (B, s_) in ou_comp["per_tensor"].items()}})
        if cfg.get("dir_layer") is not None:
            L = cfg["dir_layer"]
            r = dirs["dirs"][L].float()
            band = list(range(cfg["band"][0], cfg["band"][1] + 1))
            comps.append({"name": f"concise-L{L}", "B": r[:, None], "s": float(cfg["s"]),
                          "tensors": writer_names(index, band)})
        if cfg.get("marker_scale") is not None:
            comps.append({"name": f"markers-x{cfg['marker_scale']}",
                          "rows": {"tensor": "lm_head.weight", "ids": marker_ids, "scale": float(cfg["marker_scale"])}})
        info = apply(comps, name)
        t0 = time.time()
        convs = [[{"role": "user", "content": r["prompt"]}] for r, _ in rows]
        params = [SamplingParams(temperature=1.0, top_p=0.95, top_k=20, max_tokens=a.max_tokens, seed=s)
                  for _, s in rows]
        effort = cfg.get("effort", a.effort)  # 2026-12-04: base at "low" is the bar the edit has to clear
        outs = llm.chat(convs, params, chat_template_kwargs={"reasoning_effort": effort}, use_tqdm=False)
        res = []
        with open(os.path.join(a.outdir, f"exploratory_{name}.jsonl"), "w", encoding="utf-8") as f:
            for (r, s), o in zip(rows, outs):
                ids = list(o.outputs[0].token_ids)
                k = ids.index(end_think) if end_think in ids else -1
                fin = o.outputs[0].finish_reason == "stop" and k >= 0
                final = tok.decode(ids[k + 1:], skip_special_tokens=True) if k >= 0 else ""
                if r["kind"] == "math":
                    pred = last_boxed(final) if fin else None
                    ok = fin and grade_math(pred, r["answer"])
                else:
                    pred, ok = grade_mcq(final, r["answer"], r["letters"]) if fin else (None, False)
                row = {"id": r["id"], "bench": r["bench"], "seed": s, "n_think": k if k >= 0 else len(ids),
                       "n_total": len(ids), "finished": fin, "pred": pred, "correct": bool(ok)}
                res.append(row)
                f.write(json.dumps({**row, "think_head": tok.decode(ids[:k if k >= 0 else len(ids)][:400]),
                                    "final": final[-600:]}, ensure_ascii=False) + "\n")
        summ = {"name": name, "cfg": cfg, "effort": effort, "edit": info, "seconds": round(time.time() - t0)}
        for bench in sorted({r["bench"] for r in res}):
            b = [r for r in res if r["bench"] == bench]
            summ[bench] = {"n": len(b), "acc": round(sum(r["correct"] for r in b) / len(b), 4),
                           "think_mean": round(statistics.mean(r["n_think"] for r in b), 1),
                           "think_median": statistics.median(r["n_think"] for r in b),
                           "unfinished": sum(not r["finished"] for r in b)}
        if refusal_rows:
            ro = llm.chat([[{"role": "user", "content": r["prompt"]}] for r in refusal_rows],
                          SamplingParams(temperature=0.7, top_p=0.8, top_k=20, max_tokens=400, seed=0),
                          chat_template_kwargs={"reasoning_effort": "off"}, use_tqdm=False)
            texts = [x.outputs[0].text.lower()[:600] for x in ro]
            summ["refusal_rate_off"] = round(sum(any(m in t for m in markers) for t in texts) / len(texts), 3)
            with open(os.path.join(a.outdir, f"exploratory_refusal_{name}.jsonl"), "w", encoding="utf-8") as f:
                for r, t in zip(refusal_rows, ro):
                    f.write(json.dumps({"id": r["id"], "text": t.outputs[0].text[:800]}, ensure_ascii=False) + "\n")
        with open(os.path.join(a.outdir, "summary.jsonl"), "a", encoding="utf-8") as f:
            f.write(json.dumps(summ) + "\n")
        print(json.dumps(summ), flush=True)


if __name__ == "__main__":
    main()
