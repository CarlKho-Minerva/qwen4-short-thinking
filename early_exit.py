#!/usr/bin/env python3
"""early_exit.py - cut each training answer at the earliest point where the model already answers correctly (2026-12-04).

Why: variant A (train on the shortest correct sample) made "high" behave like base "low". The waste a Swift-style
model removes is narrower: reasoning AFTER the model already has the answer, which changes nothing. So for each
selected example we take the model's own thinking, keep only its first k steps for several k, close the thinking
there, and let the base model answer twice. The smallest k where both answers are correct is "enough thinking"; the
training example becomes that prefix plus one of those correct answers. If no prefix is enough, the example stays whole.

Runs on a GPU box with vLLM (base model). Exploratory tooling for release 2; the output is training data only.

usage: early_exit.py --model DIR --pool data/train_pool.jsonl --sel out/sft_sel.jsonl --out out/sft_sel_ee.jsonl
"""
import argparse
import json
import math
import os
import statistics
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gen import grade_math, grade_mcq, last_boxed  # noqa: E402

FRACTIONS = [0.15, 0.3, 0.45, 0.6, 0.8]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--pool", required=True)
    ap.add_argument("--sel", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    pool = {r["id"]: r for r in map(json.loads, open(a.pool, encoding="utf-8"))}
    sel = [json.loads(line) for line in open(a.sel, encoding="utf-8")]
    if a.limit:
        sel = sel[:a.limit]

    from vllm import LLM, SamplingParams
    from vllm.inputs import TokensPrompt
    llm = LLM(model=a.model, trust_remote_code=True, gpu_memory_utilization=0.90, max_model_len=40960,
              enable_prefix_caching=True, limit_mm_per_prompt={"image": 0, "video": 0},
              speculative_config={"method": "mtp", "num_speculative_tokens": 3})
    tok = llm.get_tokenizer()
    end_think = tok.convert_tokens_to_ids("</think>")

    jobs, prompts, params = [], [], []
    for i, s in enumerate(sel):
        steps = [x for x in s["think"].split("\n\n") if x.strip()]
        ks = sorted({max(1, math.ceil(f * len(steps))) for f in FRACTIONS if math.ceil(f * len(steps)) < len(steps)})
        base = tok.apply_chat_template([{"role": "user", "content": pool[s["id"]]["prompt"]}],
                                       add_generation_prompt=True, tokenize=True, reasoning_effort="high")
        base = list(base["input_ids"] if isinstance(base, dict) else base)
        for k in ks:
            prefix = "\n\n".join(steps[:k])
            ids = base + tok.encode(prefix + "\n", add_special_tokens=False) + [end_think]
            for seed in (0, 1):
                jobs.append((i, k, prefix))
                prompts.append(TokensPrompt(prompt_token_ids=ids))
                params.append(SamplingParams(temperature=1.0, top_p=0.95, top_k=20, max_tokens=1024, seed=seed))
    print(f"{len(sel)} examples, {len(jobs)} forced-answer generations", flush=True)
    outs = llm.generate(prompts, params, use_tqdm=True)

    ok = {}  # (example, k) -> list of (correct, final text)
    for (i, k, prefix), o in zip(jobs, outs):
        c = o.outputs[0]
        final = tok.decode(list(c.token_ids), skip_special_tokens=True)
        r = pool[sel[i]["id"]]
        fin = c.finish_reason == "stop"
        if r["kind"] == "math":
            good = fin and grade_math(last_boxed(final), r["answer"])
        else:
            good = fin and grade_mcq(final, r["answer"], r["letters"])[1]
        ok.setdefault((i, k), []).append((bool(good), final, prefix))

    cut, saved = 0, []
    with open(a.out, "w", encoding="utf-8", newline="\n") as f:
        for i, s in enumerate(sel):
            row = dict(s)
            full_tokens = s["n_think"]
            for k in sorted(k for (j, k) in ok if j == i):
                res = ok[(i, k)]
                if len(res) == 2 and all(g for g, _, _ in res):
                    row["think"] = res[0][2]
                    row["final"] = res[0][1].strip()
                    row["n_think"] = len(tok.encode(row["think"], add_special_tokens=False))
                    row["early_exit_steps"] = k
                    cut += 1
                    break
            saved.append(1 - row["n_think"] / max(full_tokens, 1))
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"{cut} of {len(sel)} examples cut early; mean thinking saved on top of the shortest correct sample "
          f"{statistics.mean(saved):.1%}, median {statistics.median(saved):.1%} -> {a.out}", flush=True)


if __name__ == "__main__":
    main()
