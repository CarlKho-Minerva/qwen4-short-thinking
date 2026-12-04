#!/usr/bin/env python3
"""make_train_pool.py - problems for release 2's short-answer fine-tune, kept apart from dev and test (2026-12-04).

Math: agentica-org/DeepScaleR-Preview-Dataset (MIT; AIME only up to 2023, AMC, Omni-MATH, STILL), only answers the
grader can check. Science: MMLU-Pro test questions in neither the locked 1,000 nor the 600 dev ones. Any problem whose
normalised first 120 characters match a dev or test prompt is dropped, and the script prints how many.

usage: make_train_pool.py <data_dir> <n_math> <n_mcq>
"""
import json
import os
import random
import re
import sys
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from data_prep import MATH_SUFFIX, mcq_prompt, pq  # noqa: E402


def key(text):
    return re.sub(r"[^a-z0-9]", "", text.lower())[:120]


def main():
    out, n_math, n_mcq = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
    seen, mmlu_used = set(), set()
    for fn in os.listdir(out):
        if fn.endswith(".jsonl") and (fn.startswith("test_") or fn.startswith("dev_")):
            for line in open(os.path.join(out, fn), encoding="utf-8"):
                r = json.loads(line)
                seen.add(key(r["prompt"]))
                if r["id"].startswith("mmlupro"):
                    mmlu_used.add(r["id"].split("-", 1)[1])
    url = "https://huggingface.co/datasets/agentica-org/DeepScaleR-Preview-Dataset/resolve/main/deepscaler.json"
    req = urllib.request.Request(url, headers={"User-Agent": "qwen4-race-data-prep/1.0"})
    ds = json.load(urllib.request.urlopen(req, timeout=300))
    ok = [r for r in ds if r.get("answer") and len(str(r["answer"])) <= 40 and "\\text" not in str(r["answer"])]
    dropped = [r for r in ok if key(r["problem"] + MATH_SUFFIX) in seen or key(r["problem"]) in seen]
    ok = [r for r in ok if r not in dropped]
    rng = random.Random(5)
    math_rows = [{"id": f"dsr-{i}", "bench": "train_math", "kind": "math", "prompt": r["problem"] + MATH_SUFFIX,
                  "answer": str(r["answer"])} for i, r in enumerate(rng.sample(ok, n_math))]
    mp = pq("TIGER-Lab/MMLU-Pro", "data/test-00000-of-00001.parquet")
    rest = mp[~mp.question_id.astype(str).isin(mmlu_used)]
    rows = []
    for r in rest.sample(n=n_mcq, random_state=5).itertuples():
        opts = list(r.options)
        letters = "ABCDEFGHIJ"[:len(opts)]
        q = r.question + "\n\n" + "\n".join(f"{L}. {o}" for L, o in zip(letters, opts))
        if key(mcq_prompt(q, letters)) in seen:
            continue
        rows.append({"id": f"train_mmlupro-{r.question_id}", "bench": "train_mcq", "kind": "mcq", "letters": letters,
                     "prompt": mcq_prompt(q, letters), "answer": r.answer})
    path = os.path.join(out, "train_pool.jsonl")
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        for r in math_rows + rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"{len(math_rows)} math (from {len(ok)} checkable; {len(dropped)} dropped for matching dev/test), "
          f"{len(rows)} MMLU-Pro (none of the {len(mmlu_used)} dev/test ids) -> {path}")


if __name__ == "__main__":
    main()
