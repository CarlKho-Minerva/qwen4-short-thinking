#!/usr/bin/env python3
"""data_prep_b.py - build locked test set B (2026-12-04), a fresh set no model of ours has been run on.

Why: test set A (PREREG.md) has now been used twice (Results 1 and 2). A third model judged on A alone would be a
third look at the same questions. Test B gives it a first look. Nothing here overlaps test A, the dev sets or the
training pool: HMMT February 2026 (newer than the training problems), SuperGPQA "hard" questions (a dataset we have
not touched), and 1,000 MMLU-Pro questions that are in none of test A, dev, or the training pool.

Refuses to overwrite an existing file. usage: data_prep_b.py <data_dir>
"""
import ast
import hashlib
import json
import os
import random
import sys

import pandas as pd

from data_prep import MATH_SUFFIX, mcq_prompt, pq, write


def main():
    out = sys.argv[1]
    files = []

    h = pq("MathArena/hmmt_feb_2026", "data/train-00000-of-00001.parquet")
    assert len(h) == 33, len(h)
    files.append(write(out, "testb_hmmt2026.jsonl", [
        {"id": f"hmmt26-{r.problem_idx}", "bench": "hmmt2026", "kind": "math", "prompt": r.problem + MATH_SUFFIX,
         "answer": str(r.answer)} for r in h.itertuples()], True))

    sg = pd.read_parquet("https://huggingface.co/api/datasets/m-a-p/SuperGPQA/parquet/default/train/0.parquet")
    hard = sg[sg.difficulty == "hard"].sort_values("uuid")
    pick = hard.loc[sorted(random.Random(20261205).sample(list(hard.index), 500))]
    rows = []
    for r in pick.itertuples():
        opts = r.options if not isinstance(r.options, str) else ast.literal_eval(r.options)
        opts = [str(o) for o in opts]
        letters = "ABCDEFGHIJ"[:len(opts)]
        assert r.answer_letter in letters, (r.uuid, r.answer_letter, len(opts))
        q = r.question + "\n\n" + "\n".join(f"{L}. {o}" for L, o in zip(letters, opts))
        rows.append({"id": f"sgpqa-{r.uuid}", "bench": "supergpqa_hard", "kind": "mcq", "letters": letters,
                     "category": r.discipline, "prompt": mcq_prompt(q, letters), "answer": r.answer_letter})
    files.append(write(out, "testb_supergpqa500.jsonl", rows, True))

    used = set()
    for name in ("test_mmlupro1000.jsonl", "dev_mmlupro600.jsonl", "train_pool.jsonl"):
        for line in open(os.path.join(out, name), encoding="utf-8"):
            i = json.loads(line)["id"]
            if "mmlupro" in i:
                used.add(int(i.split("-", 1)[1]))
    assert len(used) == 1000 + 600 + 987, len(used)
    mp = pq("TIGER-Lab/MMLU-Pro", "data/test-00000-of-00001.parquet")
    rest = sorted(i for i in mp.question_id.astype(int).tolist() if i not in used)
    ids = set(random.Random(20261205).sample(rest, 1000))
    rows = []
    for r in mp[mp.question_id.astype(int).isin(ids)].itertuples():
        opts = list(r.options)
        letters = "ABCDEFGHIJ"[:len(opts)]
        q = r.question + "\n\n" + "\n".join(f"{L}. {o}" for L, o in zip(letters, opts))
        rows.append({"id": f"mmluprob-{r.question_id}", "bench": "mmlupro_b", "kind": "mcq", "letters": letters,
                     "category": r.category, "prompt": mcq_prompt(q, letters), "answer": r.answer})
    files.append(write(out, "testb_mmlupro1000.jsonl", rows, True))

    with open(os.path.join(out, "SHA256SUMS_testb"), "w", newline="\n") as f:
        for name in files:
            f.write(f"{hashlib.sha256(open(os.path.join(out, name), 'rb').read()).hexdigest()}  {name}\n")
    print(open(os.path.join(out, "SHA256SUMS_testb")).read())


if __name__ == "__main__":
    main()
