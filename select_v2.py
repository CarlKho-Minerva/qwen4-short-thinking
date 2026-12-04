#!/usr/bin/env python3
"""select_v2.py - difficulty-aware training targets (2026-12-04, after adapter B failed the locked test).

Adapter B was trained on the shortest correct sample of every problem. 92% of those came from low-effort runs,
including on problems the model only sometimes solves, so it learned to be brief everywhere and lost 3.4 points on the
locked test. Here brevity is only taught where it is safe:

  reliable   low effort is right at least `--safe` of its 6 tries -> the shortest correct sample (any effort)
  needs it   otherwise, if a high-effort sample is right          -> the shortest correct HIGH-effort sample
  lucky      solved only by a minority of low-effort tries        -> dropped (nothing reliable to imitate)

Optional --student files (gen.py output of a trained student on the same pool): any problem the student got wrong in
at least one sample is forced into "needs it", the on-policy correction step.

usage: select_v2.py <out.jsonl> --base FILE [FILE ...] [--student FILE ...] [--safe 5]
"""
import argparse
import json
import statistics
from collections import defaultdict


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--base", nargs="+", required=True)
    ap.add_argument("--student", nargs="*", default=[])
    ap.add_argument("--safe", type=int, default=5)
    a = ap.parse_args()
    by = defaultdict(list)
    for p in a.base:
        for line in open(p, encoding="utf-8"):
            r = json.loads(line)
            by[r["id"]].append(r)
    student_wrong = set()
    for p in a.student:
        for line in open(p, encoding="utf-8"):
            r = json.loads(line)
            if not (r.get("correct") and r.get("finished")):
                student_wrong.add(r["id"])
    kept, kinds, lens = [], defaultdict(int), defaultdict(list)
    for pid, rs in by.items():
        good = [r for r in rs if r.get("correct") and r.get("finished")]
        low_ok = sum(1 for r in good if r["effort"] == "low")
        high_good = [r for r in good if r["effort"] == "high"]
        if low_ok >= a.safe and pid not in student_wrong:
            best, kind = min(good, key=lambda r: r["n_think"]), "reliable"
        elif high_good:
            best, kind = min(high_good, key=lambda r: r["n_think"]), "needs_it"
        else:
            kinds["dropped"] += 1
            continue
        kinds[kind] += 1
        lens[kind].append(best["n_think"])
        think, final = best["text"].split("\n</think>\n", 1)
        kept.append({"id": pid, "bench": best["bench"], "source_effort": best["effort"], "seed": best["seed"],
                     "kind": kind, "n_think": best["n_think"], "think": think, "final": final})
    with open(a.out, "w", encoding="utf-8", newline="\n") as f:
        for k in kept:
            f.write(json.dumps(k, ensure_ascii=False) + "\n")
    print(f"{len(kept)} kept: " + ", ".join(
        f"{k} {n}" + (f" (mean {statistics.mean(lens[k]):.0f} thinking tokens)" if lens[k] else "")
        for k, n in kinds.items()) + f"; student-wrong problems {len(student_wrong)} -> {a.out}")


if __name__ == "__main__":
    main()
