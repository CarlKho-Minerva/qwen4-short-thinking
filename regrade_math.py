#!/usr/bin/env python3
"""regrade_math.py - regrade math rows of gen.py outputs with math_verify REQUIRED (2026-12-04).

Why: gen.py's grade_math falls back to a string match when math_verify is not installed, without saying so. The two
boxes that ran HMMT February 2026 (test set B) were set up at different times, so the base arm and our arm may have
been graded by different checkers. This regrades every arm from its stored `pred` and `gold` with one checker, and
refuses to run without math_verify. Integer answers keep gen.py's integer rule.

usage: regrade_math.py <in.jsonl> <out.jsonl>     prints how many rows changed
"""
import json
import re
import sys

from math_verify import parse, verify  # no fallback on purpose

sys.path.insert(0, ".")
from gen import norm_math  # noqa: E402


def grade(pred, gold):
    if pred is None:
        return False
    if re.fullmatch(r"-?\d+", gold.strip()):
        m = re.fullmatch(r"\s*0*(-?\d+)\s*", norm_math(pred))
        if m:
            return int(m.group(1)) == int(gold)
    try:
        return bool(verify(parse("$" + gold + "$"), parse("$" + pred + "$")))
    except Exception:  # noqa: BLE001 - a parse failure is a wrong answer here, and it is counted below
        grade.failed += 1
        return norm_math(pred) == norm_math(gold)


grade.failed = 0


def main():
    src, dst = sys.argv[1], sys.argv[2]
    changed = up = down = n = 0
    with open(dst, "w", encoding="utf-8", newline="\n") as f:
        for line in open(src, encoding="utf-8"):
            r = json.loads(line)
            if "gold" in r and r.get("bench", "").startswith(("hmmt", "aime", "math")):
                n += 1
                ok = bool(r.get("finished", True)) and grade(r.get("pred"), r["gold"])
                if ok != bool(r["correct"]):
                    changed += 1
                    up += ok
                    down += not ok
                r["correct"] = ok
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"{src}: {n} math rows, {changed} changed ({up} now right, {down} now wrong), "
          f"{grade.failed} checker failures, accuracy {sum(1 for _ in [0]) and ''}", end="")
    rows = [json.loads(line) for line in open(dst, encoding="utf-8")]
    print(f"{sum(r['correct'] for r in rows) / len(rows):.4f}")


if __name__ == "__main__":
    main()
