"""Synthetic gen.py-style rows for the tests. No benchmark question or model output is in here.

The rows are made from a fixed random seed, so every run of the tests sees the same file. Shapes follow test set A
(a small math set with eight seeds, a mid-sized set with four, a large set with one) and test set B.
"""
import json
import random

SHAPES = {
    "A": [("gpqa_diamond", 60, 4), ("aime2026", 30, 8), ("mmlupro", 200, 1), ("ifbench", 40, 1)],
    "B": [("supergpqa_hard", 80, 2), ("hmmt2026", 33, 8), ("mmlupro_b", 200, 1)],
}


def rows(test_set, arm, seed=0):
    """arm 'base' or 'ours'. 'ours' thinks about a fifth less and is slightly less often right."""
    rng = random.Random(f"{test_set}-{seed}")  # the same items and base draws for both arms
    out = []
    for bench, n_items, n_seeds in SHAPES[test_set]:
        for i in range(n_items):
            skill = rng.random()
            length = rng.choice([150, 400, 1500, 6000, 20000])
            for s in range(n_seeds):
                u, v, w = rng.random(), rng.random(), rng.random()  # always three draws, so both arms stay aligned
                if arm == "base":
                    correct, think = u < 0.35 + 0.6 * skill, int(length * (0.5 + v))
                else:
                    correct, think = u < 0.33 + 0.6 * skill, int(length * (0.3 + 0.5 * v + 0.6 * w))
                out.append({"id": f"{bench}-{i}", "bench": bench, "seed": s, "n_think": think,
                            "correct": bool(correct), "text": "thinking\n</think>\nANSWER: A"})
    return out


def write(path, test_set, arm, seed=0):
    with open(path, "w", encoding="utf-8") as f:
        for r in rows(test_set, arm, seed):
            f.write(json.dumps(r) + "\n")
