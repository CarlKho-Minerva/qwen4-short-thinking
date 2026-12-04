#!/usr/bin/env python3
"""tail_trim.py - training targets that trim only runaway thinking (2026-12-04, after adapter B failed the test).

Finding on dev: a few very long answers hold most of the thinking tokens (on AIME, the 15% of answers past 16,000
tokens hold 71% of them; on MMLU-Pro the longest 3% hold over half). Adapter B shortened the short answers, which is
where the accuracy was. This builds the opposite training set from the base model's own high-effort samples:

  anchors   answers under --min-think tokens that were correct: kept exactly as they are, so normal behaviour stays put
  trimmed   answers of --min-think tokens or more: the thinking is cut after its first k steps for several k, the
            thinking is closed there, and the base model answers 3 times. The smallest k where all 3 are correct is
            "it already had it"; the example becomes that prefix plus one of those answers. A long answer that was
            WRONG but has such a point is kept too (the model had it and talked itself out of it).
  kept long correct long answers with no such point: kept whole (it really needed the thinking), if they fit
  dropped   wrong long answers with no sufficient point

usage: tail_trim.py --model DIR --pool data/train_pool.jsonl --samples F1[,F2..] --out FILE
                    [--min-think 4000] [--anchors 1500] [--max-keep-tokens 20000]
"""
import argparse
import json
import math
import os
import random
import statistics
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gen import grade_math, grade_mcq, last_boxed  # noqa: E402

FRACTIONS = [0.15, 0.25, 0.35, 0.45, 0.55, 0.65, 0.75, 0.85, 0.93]
N_FORCED = 3


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--pool", required=True)
    ap.add_argument("--samples", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--min-think", type=int, default=4000)
    ap.add_argument("--anchors", type=int, default=1500)
    ap.add_argument("--max-keep-tokens", type=int, default=20000)
    a = ap.parse_args()
    pool = {r["id"]: r for r in map(json.loads, open(a.pool, encoding="utf-8"))}
    rows = []
    for p in a.samples.split(","):
        rows += [json.loads(line) for line in open(p, encoding="utf-8")]
    rows = [r for r in rows if r["effort"] == "high"]
    long_rows = [r for r in rows if r["n_think"] >= a.min_think]
    short_ok = [r for r in rows if r["n_think"] < a.min_think and r.get("correct") and r.get("finished")]
    print(f"{len(rows)} high-effort samples: {len(long_rows)} long (>= {a.min_think} thinking tokens, "
          f"{sum(r['n_think'] for r in long_rows) / max(1, sum(r['n_think'] for r in rows)):.0%} of all thinking tokens), "
          f"{len(short_ok)} short and correct", flush=True)

    from vllm import LLM, SamplingParams
    from vllm.inputs import TokensPrompt
    llm = LLM(model=a.model, trust_remote_code=True, gpu_memory_utilization=0.90, max_model_len=40960,
              enable_prefix_caching=True, limit_mm_per_prompt={"image": 0, "video": 0},
              speculative_config={"method": "mtp", "num_speculative_tokens": 3})
    tok = llm.get_tokenizer()
    end_think = tok.convert_tokens_to_ids("</think>")

    jobs, prompts, params = [], [], []
    for i, r in enumerate(long_rows):
        think = r["text"].split("\n</think>\n", 1)[0]
        steps = [x for x in think.split("\n\n") if x.strip()]
        ks = sorted({max(1, math.ceil(f * len(steps))) for f in FRACTIONS if math.ceil(f * len(steps)) < len(steps)})
        base = tok.apply_chat_template([{"role": "user", "content": pool[r["id"]]["prompt"]}],
                                       add_generation_prompt=True, tokenize=True, reasoning_effort="high")
        base = list(base["input_ids"] if isinstance(base, dict) else base)
        for k in ks:
            prefix = "\n\n".join(steps[:k])
            ids = base + tok.encode(prefix + "\n", add_special_tokens=False) + [end_think]
            if len(ids) > 38000:
                continue
            for seed in range(N_FORCED):
                jobs.append((i, k, prefix))
                prompts.append(TokensPrompt(prompt_token_ids=ids))
                params.append(SamplingParams(temperature=1.0, top_p=0.95, top_k=20, max_tokens=1024, seed=seed))
    print(f"{len(jobs)} forced-answer generations", flush=True)
    outs = llm.generate(prompts, params, use_tqdm=True)
    ok = {}
    for (i, k, prefix), o in zip(jobs, outs):
        c = o.outputs[0]
        final = tok.decode(list(c.token_ids), skip_special_tokens=True)
        r = pool[long_rows[i]["id"]]
        fin = c.finish_reason == "stop"
        good = fin and (grade_math(last_boxed(final), r["answer"]) if r["kind"] == "math"
                        else grade_mcq(final, r["answer"], r["letters"])[1])
        ok.setdefault((i, k), []).append((bool(good), final, prefix))

    out_rows, kinds = [], {"trimmed": 0, "trimmed_from_wrong": 0, "kept_long": 0, "dropped": 0}
    before = after = 0
    for i, r in enumerate(long_rows):
        think = r["text"].split("\n</think>\n", 1)[0]
        final0 = r["text"].split("\n</think>\n", 1)[1] if "\n</think>\n" in r["text"] else ""
        was_right = bool(r.get("correct") and r.get("finished"))
        chosen = None
        for k in sorted(k for (j, k) in ok if j == i):
            res = ok[(i, k)]
            if len(res) == N_FORCED and all(g for g, _, _ in res):
                chosen = (res[0][2], res[0][1].strip(), k)
                break
        before += r["n_think"]
        if chosen:
            n = len(tok.encode(chosen[0], add_special_tokens=False))
            kinds["trimmed" if was_right else "trimmed_from_wrong"] += 1
            after += n
            out_rows.append({"id": r["id"], "bench": r["bench"], "source_effort": "high", "seed": r["seed"],
                             "kind": "trimmed" if was_right else "trimmed_from_wrong", "n_think": n,
                             "n_think_before": r["n_think"], "think": chosen[0], "final": chosen[1]})
        elif was_right and r["n_think"] <= a.max_keep_tokens:
            kinds["kept_long"] += 1
            after += r["n_think"]
            out_rows.append({"id": r["id"], "bench": r["bench"], "source_effort": "high", "seed": r["seed"],
                             "kind": "kept_long", "n_think": r["n_think"], "n_think_before": r["n_think"],
                             "think": think, "final": final0})
        else:
            kinds["dropped"] += 1
            after += r["n_think"]
    rng = random.Random(0)
    for r in rng.sample(short_ok, min(a.anchors, len(short_ok))):
        think, final0 = r["text"].split("\n</think>\n", 1)
        out_rows.append({"id": r["id"], "bench": r["bench"], "source_effort": "high", "seed": r["seed"],
                         "kind": "anchor", "n_think": r["n_think"], "n_think_before": r["n_think"],
                         "think": think, "final": final0})
    rng.shuffle(out_rows)
    with open(a.out, "w", encoding="utf-8", newline="\n") as f:
        for r in out_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    tr = [r for r in out_rows if r["kind"].startswith("trimmed")]
    print(f"{kinds}; anchors {sum(r['kind'] == 'anchor' for r in out_rows)}; among trimmed answers the thinking kept "
          f"is a median {statistics.median(r['n_think'] / r['n_think_before'] for r in tr):.0%} of the original; "
          f"long-answer thinking tokens {before:,} -> {after:,} ({1 - after / max(before, 1):.0%} less) -> {a.out}",
          flush=True)


if __name__ == "__main__":
    main()
