#!/usr/bin/env python3
"""combine_tail.py - one training set from several tail_trim.py outputs (2026-12-04).

Keeps every trimmed and kept-long example from all the files, and a fixed number of anchors drawn across them, so the
ratio of "normal answer, unchanged" to "runaway answer, trimmed" stays about what one file had.

usage: combine_tail.py <out.jsonl> <n_anchors> <tail1.jsonl> [<tail2.jsonl> ...]
"""
import json
import random
import statistics
import sys


def main():
    out, n_anchor, paths = sys.argv[1], int(sys.argv[2]), sys.argv[3:]
    rows = []
    for p in paths:
        rows += [json.loads(line) for line in open(p, encoding="utf-8")]
    long_rows = [r for r in rows if r["kind"] != "anchor"]
    anchors = [r for r in rows if r["kind"] == "anchor"]
    rng = random.Random(0)
    keep = long_rows + rng.sample(anchors, min(n_anchor, len(anchors)))
    rng.shuffle(keep)
    with open(out, "w", encoding="utf-8", newline="\n") as f:
        for r in keep:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    kinds = {}
    for r in keep:
        kinds[r["kind"]] = kinds.get(r["kind"], 0) + 1
    tr = [r for r in keep if r["kind"].startswith("trimmed")]
    print(f"{len(keep)} examples: {kinds}; trimmed answers keep a median "
          f"{statistics.median(r['n_think'] / r['n_think_before'] for r in tr):.0%} of their thinking; "
          f"{sum(r['n_think'] for r in keep):,} thinking tokens in all -> {out}")


if __name__ == "__main__":
    main()
