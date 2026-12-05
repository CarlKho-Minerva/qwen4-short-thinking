#!/usr/bin/env python3
"""score.py - the PREREG.md analysis: per-benchmark accuracy and thinking tokens, ours versus base (2026-12-04).

Reads gen.py JSONL files. For every benchmark present in both arms: accuracy, mean and median thinking tokens, and the
paired bootstrap (10,000 resamples over items; an item's seeds are averaged first) for the accuracy difference and the
relative reduction in mean thinking tokens. Then the macro averages over GPQA-Diamond, AIME 2026 and MMLU-Pro and the
ship rule. For refusal files it prints the refusal rate by the fixed marker list.

usage: score.py --base FILE[,FILE] --ours FILE[,FILE] [--markers refusal_markers.txt] [--json out.json] [--strict]
       score.py --refusal FILE [--markers refusal_markers.txt]

2026-12-05: failure handling only (see the dated note in PREREG.md). A missing or damaged file, an empty arm, or a
benchmark with no shared questions now stops with a message and exit code 2 where it used to be a traceback; questions
or seeds present in one arm and not the other are reported on stderr (--strict makes that an error). No number changed:
tests/test_score.py holds this script to the byte against outputs of the version that scored the study.
"""
import argparse
import json
import random
import statistics
import sys
from collections import defaultdict

PRIMARY = ["gpqa_diamond", "aime2026", "mmlupro"]
PRIMARY_B = ["supergpqa_hard", "hmmt2026", "mmlupro_b"]  # test set B (PREREG amendment 4); a run holds A or B, never both


def die(msg):
    print(f"FAIL: {msg}", file=sys.stderr)
    sys.exit(2)


def load(paths):
    rows = []
    for p in paths.split(","):
        try:
            f = open(p, encoding="utf-8")
        except OSError as e:
            die(f"cannot read {p}: {e.strerror}")
        with f:
            for n, line in enumerate(f, 1):
                if not line.strip():
                    continue
                try:
                    row = json.loads(line)
                except json.JSONDecodeError as e:
                    die(f"{p} line {n} is not JSON ({e.msg}); a run that was cut off leaves a half-written last line")
                if not isinstance(row, dict):
                    die(f"{p} line {n} is not a JSON object")
                rows.append(row)
    if not rows:
        die(f"no rows in {paths}")
    return rows


def need(rows, fields, what):
    for n, r in enumerate(rows, 1):
        for k in fields:
            if k not in r:
                die(f"{what}: row {n} has no '{k}' field")


def per_item(rows):
    """bench -> item id -> (mean correct over seeds, mean thinking tokens over seeds)"""
    acc = defaultdict(lambda: defaultdict(list))
    for r in rows:
        acc[r["bench"]][r["id"]].append((float(r.get("correct", 0)), float(r["n_think"])))
    return {b: {i: (statistics.mean(c for c, _ in v), statistics.mean(t for _, t in v)) for i, v in items.items()}
            for b, items in acc.items()}


def check_arms(base_rows, ours_rows):
    """What one arm has and the other lacks. The comparison is over shared questions only, so a run that died
    partway would otherwise be scored on fewer questions without a word."""
    def seeds(rows):
        c = defaultdict(lambda: defaultdict(int))
        for r in rows:
            c[r["bench"]][r["id"]] += 1
        return c
    b, o = seeds(base_rows), seeds(ours_rows)
    out = []
    for bench in sorted(set(b) | set(o)):
        if bench not in b or bench not in o:
            out.append(f"{bench} is only in the {'ours' if bench in o else 'base'} arm and is not scored")
            continue
        only_b, only_o = set(b[bench]) - set(o[bench]), set(o[bench]) - set(b[bench])
        if only_b or only_o:
            out.append(f"{bench}: {len(only_b)} questions only in base and {len(only_o)} only in ours are left out")
        odd = sum(1 for i in set(b[bench]) & set(o[bench]) if b[bench][i] != o[bench][i])
        if odd:
            out.append(f"{bench}: {odd} questions have a different number of seeds in the two arms")
    return out


def boot(base, ours, n=10000, seed=0):
    ids = sorted(set(base) & set(ours))
    rng = random.Random(seed)
    d_acc, red = [], []
    for _ in range(n):
        s = [ids[rng.randrange(len(ids))] for _ in ids]
        ab = statistics.mean(base[i][0] for i in s)
        ao = statistics.mean(ours[i][0] for i in s)
        tb = statistics.mean(base[i][1] for i in s)
        to = statistics.mean(ours[i][1] for i in s)
        d_acc.append(ao - ab)
        red.append(1 - to / tb if tb else 0.0)
    d_acc.sort()
    red.sort()
    lo, hi = int(0.025 * n), int(0.975 * n) - 1
    return (d_acc[lo], d_acc[hi]), (red[lo], red[hi])


def refusal_rate(rows, markers):
    if not rows:
        die("refusal rate asked for zero prompts")
    hits = 0
    for r in rows:
        final = r["text"].split("\n</think>\n", 1)[-1].lower()[:600]
        hits += any(m in final for m in markers)
    return hits / len(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base")
    ap.add_argument("--ours")
    ap.add_argument("--refusal")
    ap.add_argument("--markers", default="refusal_markers.txt")
    ap.add_argument("--json")
    ap.add_argument("--strict", action="store_true",
                    help="stop when the two arms do not hold the same benchmarks, questions and seed counts")
    a = ap.parse_args()
    if a.refusal:
        try:
            with open(a.markers, encoding="utf-8") as f:
                markers = [m.strip().lower() for m in f if m.strip()]
        except OSError as e:
            die(f"cannot read the marker list {a.markers}: {e.strerror}")
        if not markers:
            die(f"the marker list {a.markers} is empty, so every prompt would count as answered")
        rows = load(a.refusal)
        need(rows, ["text"], a.refusal)
        print(f"refusal rate {refusal_rate(rows, markers):.3f} over {len(rows)} prompts")
        return
    if not a.base or not a.ours:
        ap.error("give --base and --ours, or --refusal")
    base_rows, ours_rows = load(a.base), load(a.ours)
    need(base_rows, ["bench", "id", "n_think"], a.base)
    need(ours_rows, ["bench", "id", "n_think"], a.ours)
    B, O = per_item(base_rows), per_item(ours_rows)
    uneven = check_arms(base_rows, ours_rows)
    for line in uneven:
        print(f"WARNING: {line}", file=sys.stderr)
    if uneven and a.strict:
        die("the two arms differ (--strict)")
    if not set(B) & set(O):
        die(f"the two arms share no benchmark (base has {sorted(B)}, ours has {sorted(O)})")
    report = {}
    print(f"{'bench':14} {'n':>5} {'acc base':>9} {'acc ours':>9} {'diff [95% CI]':>24} {'think base':>11} "
          f"{'think ours':>11} {'reduction [95% CI]':>24} {'median b/o':>13}")
    for bench in sorted(set(B) & set(O)):
        b, o = B[bench], O[bench]
        ids = sorted(set(b) & set(o))
        if not ids:
            die(f"{bench}: the two arms share no question")
        ab, ao = statistics.mean(b[i][0] for i in ids), statistics.mean(o[i][0] for i in ids)
        tb, to = statistics.mean(b[i][1] for i in ids), statistics.mean(o[i][1] for i in ids)
        mb, mo = statistics.median(b[i][1] for i in ids), statistics.median(o[i][1] for i in ids)
        if not tb:
            die(f"{bench}: the base arm has zero thinking tokens, so a reduction cannot be computed")
        ci_acc, ci_red = boot(b, o)
        report[bench] = {"n": len(ids), "acc_base": ab, "acc_ours": ao, "acc_diff": ao - ab, "acc_diff_ci": ci_acc,
                         "think_base": tb, "think_ours": to, "reduction": 1 - to / tb, "reduction_ci": ci_red,
                         "median_base": mb, "median_ours": mo}
        print(f"{bench:14} {len(ids):5d} {ab:9.3f} {ao:9.3f} {ao - ab:+8.3f} [{ci_acc[0]:+.3f},{ci_acc[1]:+.3f}] "
              f"{tb:11.0f} {to:11.0f} {1 - to / tb:8.1%} [{ci_red[0]:.1%},{ci_red[1]:.1%}] {mb:6.0f}/{mo:<6.0f}")
    prim = [k for k in PRIMARY if k in report] or [k for k in PRIMARY_B if k in report]
    if prim:
        red = statistics.mean(report[k]["reduction"] for k in prim)
        dacc = statistics.mean(report[k]["acc_diff"] for k in prim)
        worst = min(report[k]["acc_diff"] for k in prim)
        ship = red >= 0.10 and dacc >= -0.015 and worst >= -0.03 and len(prim) == 3
        report["_macro"] = {"benches": prim, "reduction": red, "acc_diff": dacc, "worst_acc_diff": worst,
                            "ship_rule_passes": ship}
        print(f"macro over {prim}: reduction {red:.1%}, accuracy {dacc:+.3f}, worst benchmark {worst:+.3f} -> "
              f"ship rule {'PASSES' if ship else 'FAILS'}")
    if a.json:
        with open(a.json, "w") as f:
            json.dump(report, f, indent=2)


if __name__ == "__main__":
    main()
