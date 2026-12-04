#!/usr/bin/env python3
"""capture.py - record Qwen4's internal state right before it re-checks versus right before it carries on (2026-12-04).

Runs on the GPU box over the base model's own dev-set traces (gen.py output, exploratory). Each thought is split into
steps at blank lines, the SEAL way. A step is "reflect" when it opens like a re-check or a change of course ("Wait",
"Hmm", "Let me double-check", "Alternatively", ...) and "exec" otherwise. For every step boundary we keep the stream
SUM of the four hyper-connection streams after each of the 40 layers, at the last token before the next step (the
blank-line token), labelled by what came next. The model is the plain base; capture uses vLLM's own forward with
hooks (edit_ext.EditExt), eager mode, prefix caching off, one sequence per forward.

usage: capture.py --model DIR --traces FILE[,FILE] --out FILE.pt [--max-tokens 16384] [--per-trace 48]
"""
import argparse
import json
import os
import random
import re
import time

import torch

REFLECT = re.compile(
    r"^\W*(wait|hmm+|hold on|hang on|but wait|actually|oh wait|oops|no wait|"
    r"let me (double[- ]?check|check|verify|re-?check|re-?examine|reconsider|re-?verify|re-?compute|re-?calculate|"
    r"confirm|make sure|go back|re-?read|re-?think|think again|see if|be careful|recount|sanity)|"
    r"double[- ]?check|to (double[- ]?)?check|to verify|verify|verifying|checking|sanity check|"
    r"is (that|this|it) (right|correct)|but let me|but i should|but is (that|this|it)|but hold|but actually|"
    r"alternatively|another (approach|way|method)|or maybe|maybe i|on second thought|let'?s (double|verify|check|re))",
    re.I)


def label(step):
    return "reflect" if REFLECT.match(step.strip()[:80]) else "exec"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--traces", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-tokens", type=int, default=16384)
    ap.add_argument("--per-trace", type=int, default=48)
    ap.add_argument("--min-think", type=int, default=200)
    a = ap.parse_args()

    traces = []
    for path in a.traces.split(","):
        traces += [json.loads(line) for line in open(path, encoding="utf-8")]
    traces = [t for t in traces if t["finished"] and t["n_think"] >= a.min_think]
    prompts = {}
    for path in ["data/dev_aime2425.jsonl", "data/dev_mmlupro600.jsonl", "data/dev_math500.jsonl"]:
        for line in open(path, encoding="utf-8"):
            r = json.loads(line)
            prompts[r["id"]] = r["prompt"]
    print(f"{len(traces)} traces with at least {a.min_think} thinking tokens", flush=True)

    from vllm import LLM, SamplingParams
    from vllm.inputs import TokensPrompt
    llm = LLM(model=a.model, trust_remote_code=True, enforce_eager=True, enable_prefix_caching=False,
              max_model_len=a.max_tokens + 8192, max_num_batched_tokens=a.max_tokens + 8192,
              gpu_memory_utilization=0.85, limit_mm_per_prompt={"image": 0, "video": 0},
              worker_extension_cls="edit_ext.EditExt")
    print("hooks:", llm.collective_rpc("install_capture"), flush=True)
    tok = llm.get_tokenizer()
    rng = random.Random(0)

    X, Y, meta = [], [], []
    counts = {"reflect": 0, "exec": 0}
    t0 = time.time()
    for ti, t in enumerate(traces):
        think = t["text"].split("\n</think>\n", 1)[0]
        steps = [s for s in think.split("\n\n") if s.strip()]
        if len(steps) < 3:
            continue
        ids = tok.apply_chat_template([{"role": "user", "content": prompts[t["id"]]}], add_generation_prompt=True,
                                      tokenize=True, reasoning_effort="high")
        if isinstance(ids, dict):
            ids = ids["input_ids"]
        ids = list(ids)
        bounds = []  # (position of the last token before step k+1, label of step k+1, step text head)
        for k, s in enumerate(steps[:-1]):
            ids += tok.encode(s + "\n\n", add_special_tokens=False)
            if len(ids) > a.max_tokens:
                break
            bounds.append((len(ids) - 1, label(steps[k + 1]), steps[k + 1].strip()[:60]))
        ids = ids[:a.max_tokens]
        bounds = [b for b in bounds if b[0] < len(ids)]
        ref = [b for b in bounds if b[1] == "reflect"]
        exe = [b for b in bounds if b[1] == "exec"]
        if not ref or not exe:
            continue
        rng.shuffle(ref)
        rng.shuffle(exe)
        keep = ref[:a.per_trace // 2] + exe[:a.per_trace - min(len(ref), a.per_trace // 2)]
        keep.sort()
        pos = [b[0] for b in keep]
        llm.collective_rpc("set_capture", args=(len(ids), pos))
        llm.generate([TokensPrompt(prompt_token_ids=ids)], SamplingParams(max_tokens=1), use_tqdm=False)
        res = llm.collective_rpc("get_capture")[0]
        if not res["ok"]:
            raise RuntimeError(f"capture failed on {t['id']}: hook shapes {res['shapes']}")
        if ti == 0:
            print("hook shapes (hs, mlp_out, inj):", res["shapes"], "layers", len(res["layers"]), flush=True)
        x = torch.load(res["path"])
        os.remove(res["path"])
        X.append(x)
        for b in keep:
            Y.append(1 if b[1] == "reflect" else 0)
            counts[b[1]] += 1
            meta.append({"trace": t["id"], "seed": t["seed"], "pos": b[0], "next": b[2]})
        if ti % 50 == 0:
            print(f"{ti}/{len(traces)} traces, {counts}, {time.time() - t0:.0f} s", flush=True)
    X = torch.cat(X)
    torch.save({"X": X, "y": torch.tensor(Y), "meta": meta, "layers": res["layers"]}, a.out)
    print(f"saved {tuple(X.shape)} states, {counts}, to {a.out} in {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
