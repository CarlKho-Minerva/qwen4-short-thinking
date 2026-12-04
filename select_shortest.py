#!/usr/bin/env python3
"""select_shortest.py - release 2's training set: the model's own shortest correct answer per problem (2026-12-04).

Reads gen.py outputs for the training pool (several seeds, low and high effort). Per problem it keeps the finished,
correct sample with the fewest thinking tokens, and drops problems with no correct sample (the model never solved
them, so there is nothing of its own to imitate). Every kept example is written as a high-effort conversation: the
point is to teach the model, at "high", to stop as soon as a correct line of thought is done, the way its own best
attempt did. Prints the saving against the median correct high-effort sample of the same problem.

usage: select_shortest.py <out.jsonl> <gen_output.jsonl> [<gen_output.jsonl> ...]
"""
import json
import statistics
import sys
from collections import defaultdict


def main():
    out, paths = sys.argv[1], sys.argv[2:]
    by = defaultdict(list)
    for p in paths:
        for line in open(p, encoding="utf-8"):
            r = json.loads(line)
            by[r["id"]].append(r)
    kept, saving, from_low, unsolved = [], [], 0, 0
    for pid, rs in by.items():
        good = [r for r in rs if r.get("correct") and r.get("finished")]
        if not good:
            unsolved += 1
            continue
        best = min(good, key=lambda r: r["n_think"])
        hi = [r["n_think"] for r in good if r["effort"] == "high"]
        if hi:
            saving.append(1 - best["n_think"] / max(statistics.median(hi), 1))
        from_low += best["effort"] == "low"
        think, final = best["text"].split("\n</think>\n", 1)
        kept.append({"id": pid, "bench": best["bench"], "source_effort": best["effort"], "seed": best["seed"],
                     "n_think": best["n_think"], "think": think, "final": final})
    with open(out, "w", encoding="utf-8", newline="\n") as f:
        for k in kept:
            f.write(json.dumps(k, ensure_ascii=False) + "\n")
    print(f"{len(kept)} problems kept, {unsolved} never solved; {from_low} of the shortest came from low effort; "
          f"median saving against the median correct high answer {statistics.median(saving):.1%} "
          f"(mean {statistics.mean(saving):.1%}) -> {out}")


if __name__ == "__main__":
    main()
