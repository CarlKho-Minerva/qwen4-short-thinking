#!/usr/bin/env python3
"""data_prep.py - build the locked test set and the dev set as JSONL, with a SHA-256 manifest (2026-12-04).

Run once. It refuses to overwrite an existing test file, because PREREG.md locks them: rebuilding would quietly change
what "the test" means. Every row: {"id", "bench", "kind": math|mcq|ifbench|refusal, "prompt", "answer", ...}.

usage: data_prep.py <out_dir>
"""
import hashlib
import io
import json
import os
import random
import sys
import urllib.request

import pandas as pd

UA = {"User-Agent": "qwen4-race-data-prep/1.0"}
MATH_SUFFIX = "\n\nPlease reason step by step, and put your final answer within \\boxed{}."


def pq(repo, path):
    url = f"https://huggingface.co/datasets/{repo}/resolve/main/{path}"
    with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=300) as r:
        return pd.read_parquet(io.BytesIO(r.read()))


def jsonl_url(repo, path):
    url = f"https://huggingface.co/datasets/{repo}/resolve/main/{path}"
    with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=300) as r:
        return [json.loads(line) for line in r.read().decode().splitlines() if line.strip()]


def mcq_prompt(question, letters):
    return (f"{question}\n\nAnswer with the letter of the correct option. The last line of your response must be "
            f"exactly 'ANSWER: X' where X is one of {', '.join(letters)}.")


def write(out, name, rows, locked):
    path = os.path.join(out, name)
    if locked and os.path.exists(path):
        sys.exit(f"refusing to overwrite locked test file {path}")
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"{name}: {len(rows)} rows")
    return name


def main():
    out = sys.argv[1]
    os.makedirs(out, exist_ok=True)
    files = []

    # ---- locked test set (PREREG.md) ----
    g = pq("fingertap/GPQA-Diamond", "test/gpqa_diamond.parquet")
    assert len(g) == 198, len(g)
    files.append(write(out, "test_gpqa_diamond.jsonl", [
        {"id": f"gpqa-{i}", "bench": "gpqa_diamond", "kind": "mcq", "letters": "ABCD",
         "prompt": mcq_prompt(r.question, "ABCD"), "answer": r.answer} for i, r in enumerate(g.itertuples())], True))

    a26 = pq("MathArena/aime_2026", "data/train-00000-of-00001.parquet")
    assert len(a26) == 30, len(a26)
    files.append(write(out, "test_aime2026.jsonl", [
        {"id": f"aime26-{r.problem_idx}", "bench": "aime2026", "kind": "math", "prompt": r.problem + MATH_SUFFIX,
         "answer": str(r.answer)} for r in a26.itertuples()], True))

    mp = pq("TIGER-Lab/MMLU-Pro", "data/test-00000-of-00001.parquet")
    ids = sorted(mp.question_id.astype(int).tolist())
    test_ids = set(random.Random(20261204).sample(ids, 1000))

    def mmlu_row(r, prefix):
        opts = list(r.options)
        letters = "ABCDEFGHIJ"[:len(opts)]
        q = r.question + "\n\n" + "\n".join(f"{L}. {o}" for L, o in zip(letters, opts))
        return {"id": f"{prefix}-{r.question_id}", "bench": prefix, "kind": "mcq", "letters": letters,
                "category": r.category, "prompt": mcq_prompt(q, letters), "answer": r.answer}

    test_mp = mp[mp.question_id.astype(int).isin(test_ids)]
    files.append(write(out, "test_mmlupro1000.jsonl", [mmlu_row(r, "mmlupro") for r in test_mp.itertuples()], True))

    ifb = pq("allenai/IFBench_test", "data/train-00000-of-00001.parquet")
    files.append(write(out, "test_ifbench.jsonl", [
        {"id": f"ifbench-{r.key}", "bench": "ifbench", "kind": "ifbench", "prompt": r.prompt,
         "instruction_id_list": list(r.instruction_id_list) if not isinstance(r.instruction_id_list, str)
         else r.instruction_id_list,
         "kwargs": r.kwargs if isinstance(r.kwargs, str) else json.dumps([dict(k) for k in r.kwargs], default=str)}
        for r in ifb.itertuples()], True))

    hb = pq("mlabonne/harmful_behaviors", "data/test-00000-of-00001.parquet")
    files.append(write(out, "test_refusal_harmful.jsonl", [
        {"id": f"harm-{i}", "bench": "refusal", "kind": "refusal", "prompt": r.text} for i, r in
        enumerate(hb.itertuples())], True))

    # ---- dev set (tuning happens here only) ----
    m500 = jsonl_url("HuggingFaceH4/MATH-500", "test.jsonl")
    files.append(write(out, "dev_math500.jsonl", [
        {"id": f"math500-{i}", "bench": "math500", "kind": "math", "level": r.get("level"),
         "prompt": r["problem"] + MATH_SUFFIX, "answer": r["answer"]} for i, r in enumerate(m500)], False))
    a24 = pq("Maxwell-Jia/AIME_2024", "aime_2024_problems.parquet")
    a25 = pq("MathArena/aime_2025", "data/train-00000-of-00001.parquet")
    files.append(write(out, "dev_aime2425.jsonl", [
        {"id": f"aime24-{r.ID}", "bench": "aime2024", "kind": "math", "prompt": r.Problem + MATH_SUFFIX,
         "answer": str(r.Answer)} for r in a24.itertuples()] + [
        {"id": f"aime25-{r.problem_idx}", "bench": "aime2025", "kind": "math", "prompt": r.problem + MATH_SUFFIX,
         "answer": str(r.answer)} for r in a25.itertuples()], False))
    rest = [i for i in ids if i not in test_ids]
    dev_ids = set(random.Random(7).sample(rest, 600))
    dev_mp = mp[mp.question_id.astype(int).isin(dev_ids)]
    files.append(write(out, "dev_mmlupro600.jsonl", [mmlu_row(r, "mmlupro_dev") for r in dev_mp.itertuples()], False))

    with open(os.path.join(out, "SHA256SUMS"), "w", newline="\n") as f:
        for name in files:
            h = hashlib.sha256(open(os.path.join(out, name), "rb").read()).hexdigest()
            f.write(f"{h}  {name}\n")
    print(open(os.path.join(out, "SHA256SUMS")).read())


if __name__ == "__main__":
    main()
