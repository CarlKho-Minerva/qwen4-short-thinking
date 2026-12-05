#!/usr/bin/env python3
"""make_tables.py - every number and table of the paper, from the result files (2026-12-04).

Reads ../results/attempt{1,2,3}/*.json and ../results/uncensored/*.json (written by score.py) and prereg_numbers.json (numbers that exist only as
prose in PREREG.md, copied there with their section). Writes, next to this file:

  numbers.tex      one \\newcommand per number used in the prose
  tab_summary.tex  the six comparisons, macro-averaged, with the ship rule's verdict on the numbers
  tab_detail.tex   every benchmark of every comparison, with the paired-bootstrap 95% intervals

Nothing is rounded twice: every figure is formatted here once, from the full-precision value in the JSON.
It fails loudly (non-zero exit) when a file or a field is missing or when the JSON disagrees with the ship rule.

usage: python make_tables.py
"""
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "..", "results")

# prefix -> (file, test set, arm label for tables, what the run was)
RUNS = {
    "One":       ("attempt1/main_concise.json",          "A", "Attempt 1: shortest-correct adapter, strength 1.25", "first look, deciding"),
    "Two":       ("attempt2/main_tail.json",             "A", "Attempt 2: tail-trim adapter, strength 1.0",          "second look, deciding"),
    "ThreeB":    ("attempt3/main_tldr_B.json",           "B", "Attempt 3: tail-trim adapter, strength 1.05",         "first look, deciding"),
    "ThreeA":    ("attempt3/main_tldr_A.json",           "A", "Attempt 3: tail-trim adapter, strength 1.05",         "third look, not deciding"),
    "LowA":      ("attempt1/base_low_vs_high.json",      "A", "Base model at low effort",                            "registered baseline"),
    "LowB":      ("attempt3/B_base_low_vs_high.json",    "B", "Base model at low effort",                            "registered baseline"),
    # secondary comparisons, used in the prose only
    "Ou":        ("attempt1/ou_vs_base.json",            "A", "Refusal edit alone", "secondary"),
    "OneUnc":    ("attempt1/oursunc_vs_base.json",       "A", "Attempt 1 plus refusal edit", "secondary"),
    "TwoLow":    ("attempt2/tail_low_vs_base_low.json",  "A", "Attempt 2 at low against base at low", "secondary"),
    "ThreeLowB": ("attempt3/B_tldr_low_vs_base_low.json", "B", "Attempt 3 at low against base at low", "secondary"),
    # the uncensored twin (attempt 3 plus the refusal edit), registered in Amendment 5 before its runs; prose only
    "UncB":      ("uncensored/unc_B.json",               "B", "Attempt 3 plus refusal edit", "secondary"),
    "UncA":      ("uncensored/unc_A.json",               "A", "Attempt 3 plus refusal edit", "secondary"),
    "UncOu":     ("uncensored/unc_vs_ou_A.json",         "A", "Attempt 3 plus refusal edit against the refusal edit alone", "secondary"),
}
TABLE_RUNS = ["One", "Two", "ThreeB", "ThreeA", "LowA", "LowB"]

BENCH = {  # key in the JSON -> (macro suffix, name in tables)
    "gpqa_diamond":   ("Gpqa",  "GPQA-Diamond"),
    "aime2026":       ("Aime",  "AIME 2026"),
    "mmlupro":        ("Mmlu",  "MMLU-Pro"),
    "ifbench":        ("If",    "IFBench (strict)"),
    "supergpqa_hard": ("Sgpqa", "SuperGPQA, hard"),
    "hmmt2026":       ("Hmmt",  "HMMT Feb 2026"),
    "mmlupro_b":      ("MmluB", "MMLU-Pro, second slice"),
}
ORDER = ["gpqa_diamond", "aime2026", "mmlupro", "ifbench", "supergpqa_hard", "hmmt2026", "mmlupro_b"]

# the ship rule, as registered (design constants)
RULE_MIN_CUT, RULE_MAX_MEAN_LOSS, RULE_MAX_ONE_LOSS = 0.10, 0.015, 0.03


def pct(x, nd=1):
    """0.347 -> 34.7\\%; a negative value gets a real minus sign"""
    s = f"{100 * x:.{nd}f}\\%"
    return "$-$" + s[1:] if s.startswith("-") else s


def pts(x, nd=1):
    """-0.034 -> $-3.4$ (accuracy points, signed)"""
    return f"${100 * x:+.{nd}f}$"


def absval(x, nd=1):
    return f"{abs(100 * x):.{nd}f}"


def tok(x):
    return f"{x:,.0f}"


def load(rel):
    path = os.path.join(RES, rel)
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def main():
    with open(os.path.join(HERE, "prereg_numbers.json"), encoding="utf-8") as f:
        prereg = json.load(f)

    macros = {}  # name -> (tex, where it came from)

    def put(name, tex, src):
        if not re.fullmatch(r"[A-Za-z]+", name):
            sys.exit(f"FAIL: macro name {name!r} is not letters only")
        if name in macros:
            sys.exit(f"FAIL: macro {name} defined twice")
        macros[name] = (tex, src)

    data = {}
    for p, (rel, _set, _label, _what) in RUNS.items():
        d = load(rel)
        data[p] = d
        m = d["_macro"]
        # the verdict in the file must be what the registered rule gives on the file's own numbers
        want = (m["reduction"] >= RULE_MIN_CUT and m["acc_diff"] >= -RULE_MAX_MEAN_LOSS
                and m["worst_acc_diff"] >= -RULE_MAX_ONE_LOSS and len(m["benches"]) == 3)
        if want != m["ship_rule_passes"]:
            sys.exit(f"FAIL: {rel} says ship_rule_passes={m['ship_rule_passes']} but its numbers give {want}")
        put(f"{p}Cut", pct(m["reduction"]), rel)
        put(f"{p}CutAbs", pct(abs(m["reduction"])), rel)
        put(f"{p}Acc", pts(m["acc_diff"]), rel)
        put(f"{p}AccAbs", absval(m["acc_diff"]), rel)
        put(f"{p}AccFine", pts(m["acc_diff"], 2), rel)
        put(f"{p}Worst", pts(m["worst_acc_diff"]), rel)
        put(f"{p}WorstAbs", absval(m["worst_acc_diff"]), rel)
        for b, r in d.items():
            if b == "_macro":
                continue
            s = BENCH[b][0]
            put(f"{p}{s}N", f"{r['n']:,}", rel)
            put(f"{p}{s}AccBase", pct(r["acc_base"]), rel)
            put(f"{p}{s}AccOurs", pct(r["acc_ours"]), rel)
            put(f"{p}{s}Diff", pts(r["acc_diff"]), rel)
            put(f"{p}{s}DiffAbs", absval(r["acc_diff"]), rel)
            put(f"{p}{s}DiffLo", pts(r["acc_diff_ci"][0]), rel)
            put(f"{p}{s}DiffHi", pts(r["acc_diff_ci"][1]), rel)
            put(f"{p}{s}TokBase", tok(r["think_base"]), rel)
            put(f"{p}{s}TokOurs", tok(r["think_ours"]), rel)
            put(f"{p}{s}Cut", pct(r["reduction"]), rel)
            put(f"{p}{s}CutAbs", pct(abs(r["reduction"])), rel)
            put(f"{p}{s}CutLo", pct(r["reduction_ci"][0]), rel)
            put(f"{p}{s}CutHi", pct(r["reduction_ci"][1]), rel)
            put(f"{p}{s}MedBase", tok(r["median_base"]), rel)
            put(f"{p}{s}MedOurs", tok(r["median_ours"]), rel)

    # derived counts used in the prose (computed, never typed)
    six = [(p, b) for p in ("ThreeA", "ThreeB") for b in data[p]["_macro"]["benches"]]
    within = sum(abs(data[p][b]["acc_diff"]) < 0.01 for p, b in six)
    words = {0: "none", 1: "one", 2: "two", 3: "three", 4: "four", 5: "five", 6: "six"}
    put("ThreeWithinPoint", words[within], "attempt3/main_tldr_A.json + main_tldr_B.json: accuracy benchmarks within 1 point of base")
    put("ThreeBenchTotal", words[len(six)], "attempt3: accuracy benchmarks over both test sets")
    cuts = [data[p][b]["reduction"] for p, b in six if abs(data[p][b]["acc_diff"]) < 0.01]
    put("ThreeWithinCutLo", f"{100 * min(cuts):.0f}", "attempt3: smallest cut among those benchmarks")
    put("ThreeWithinCutHi", f"{100 * max(cuts):.0f}\\%", "attempt3: largest cut among those benchmarks")
    put("FailedAttempts", words[sum(not data[p]["_macro"]["ship_rule_passes"] for p in ("One", "Two", "ThreeB"))],
        "deciding runs whose ship_rule_passes is false")
    put("LowSetsMeeting", {0: "neither", 1: "one", 2: "both"}[sum(data[p]["_macro"]["ship_rule_passes"] for p in ("LowA", "LowB"))],
        "base-low runs whose numbers meet the rule")
    put("RuleMinCut", f"{100 * RULE_MIN_CUT:.0f}\\%", "PREREG.md, Endpoints and ship rule")
    put("RuleMeanLoss", f"{100 * RULE_MAX_MEAN_LOSS:.1f}", "PREREG.md, Endpoints and ship rule")
    put("RuleOneLoss", f"{100 * RULE_MAX_ONE_LOSS:.0f}", "PREREG.md, Endpoints and ship rule")
    hci = data["ThreeB"]["hmmt2026"]["acc_diff_ci"]
    put("ThreeBHmmtDiffWidth", f"{100 * (hci[1] - hci[0]):.1f}", "attempt3/main_tldr_B.json: width of the HMMT accuracy interval")
    put("HmmtProblems", f"{data['ThreeB']['hmmt2026']['n']}", "attempt3/main_tldr_B.json")

    for name, e in prereg["macros"].items():
        put(name, e["tex"], e["source"])

    with open(os.path.join(HERE, "numbers.tex"), "w", encoding="utf-8", newline="\n") as f:
        f.write("% Written by make_tables.py from results/*.json and prereg_numbers.json. Do not edit by hand.\n")
        for name, (tex, src) in macros.items():
            f.write(f"\\newcommand{{\\{name}}}{{{tex}}}  % {src}\n")

    # --- summary table -------------------------------------------------------------------------------------------
    rows = []
    for p in TABLE_RUNS:
        _rel, tset, label, what = RUNS[p]
        m = data[p]["_macro"]
        verdict = "met" if m["ship_rule_passes"] else "not met"
        rows.append(f"{label} & {tset} & {what} & {pct(m['reduction'])} & {pts(m['acc_diff'])} & "
                    f"{pts(m['worst_acc_diff'])} & {verdict} \\\\")
    with open(os.path.join(HERE, "tab_summary.tex"), "w", encoding="utf-8", newline="\n") as f:
        f.write("% Written by make_tables.py. Do not edit by hand.\n"
                "\\begin{tabular}{@{}>{\\raggedright\\arraybackslash}p{4.6cm}clrrrl@{}}\n\\toprule\n"
                "Compared with the base model at high effort & Set & Status of the run & Thinking cut & "
                "Mean acc. & Worst acc. & Rule's numbers \\\\\n\\midrule\n")
        f.write("\n".join(rows[:4]) + "\n\\midrule\n" + "\n".join(rows[4:]) + "\n\\bottomrule\n\\end{tabular}\n")

    # --- detail table --------------------------------------------------------------------------------------------
    with open(os.path.join(HERE, "tab_detail.tex"), "w", encoding="utf-8", newline="\n") as f:
        f.write("% Written by make_tables.py. Do not edit by hand.\n"
                "\\begin{tabular}{@{}lrrrlrrl@{}}\n\\toprule\n"
                " & & \\multicolumn{3}{c}{Accuracy} & \\multicolumn{3}{c}{Mean thinking tokens} \\\\\n"
                "\\cmidrule(lr){3-5}\\cmidrule(l){6-8}\n"
                "Benchmark & Items & Base & Model & Difference [95\\% CI] & Base & Model & Reduction [95\\% CI] \\\\\n")
        for p in TABLE_RUNS:
            _rel, tset, label, what = RUNS[p]
            d = data[p]
            f.write(f"\\midrule\n\\multicolumn{{8}}{{@{{}}l}}{{\\textit{{{label}, test set {tset} ({what})}}}} \\\\\n")
            for b in ORDER:
                if b not in d:
                    continue
                r = d[b]
                f.write(f"{BENCH[b][1]} & {r['n']:,} & {pct(r['acc_base'])} & {pct(r['acc_ours'])} & "
                        f"{pts(r['acc_diff'])} [{pts(r['acc_diff_ci'][0])}, {pts(r['acc_diff_ci'][1])}] & "
                        f"{tok(r['think_base'])} & {tok(r['think_ours'])} & "
                        f"{pct(r['reduction'])} [{pct(r['reduction_ci'][0])}, {pct(r['reduction_ci'][1])}] \\\\\n")
        f.write("\\bottomrule\n\\end{tabular}\n")

    print(f"wrote numbers.tex ({len(macros)} macros), tab_summary.tex, tab_detail.tex")
    for p in TABLE_RUNS:
        m = data[p]["_macro"]
        print(f"  {p:7} cut {100 * m['reduction']:5.1f}%  acc {100 * m['acc_diff']:+.1f}  worst {100 * m['worst_acc_diff']:+.1f}"
              f"  rule's numbers {'met' if m['ship_rule_passes'] else 'not met'}")


if __name__ == "__main__":
    main()
