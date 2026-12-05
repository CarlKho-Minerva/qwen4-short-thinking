#!/usr/bin/env python3
"""make_social_chart.py - one picture of the whole result, every number read from results/*.json (2026-12-04).

x: percent fewer thinking tokens than base Qwen4 at high effort. y: accuracy change in points. The shaded box is the
pass rule written down before testing (at least 10% fewer tokens, at most 1.5 points lost on average).
usage: make_social_chart.py <out.png>
"""
import json
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

R = "results/"
POINTS = [  # (file, label, colour, marker, label offset)
    ("attempt1/main_concise.json", "Model 1\nshortest answers", "#c0392b", "o", (8, -30)),
    ("attempt2/main_tail.json", "Model 2\ntrim runaways", "#c0392b", "o", (14, 30)),
    ("attempt3/main_tldr_B.json", "Model 3 (published)\nfresh test set", "#c0392b", "o", (10, -34)),
    ("attempt1/base_low_vs_high.json", "Plain Qwen4,\neffort set to low", "#1f7a4d", "s", (-175, 34)),
    ("attempt3/B_base_low_vs_high.json", "Plain Qwen4, low\n(fresh test set)", "#1f7a4d", "s", (16, 4)),
]


def main():
    fig, ax = plt.subplots(figsize=(12, 6.75), dpi=160)
    fig.patch.set_facecolor("#fbfaf7")
    ax.set_facecolor("#fbfaf7")
    ax.axhspan(-1.5, 1.2, xmin=0, xmax=1, color="#1f7a4d", alpha=0.0)
    ax.fill_between([10, 42], -1.5, 1.2, color="#1f7a4d", alpha=0.10, linewidth=0)
    ax.text(41.5, 0.95, "our pass rule, written down first", ha="right", va="top", fontsize=12, color="#1f7a4d")
    ax.axhline(0, color="#888", linewidth=0.8)
    for path, label, col, mk, off in POINTS:
        m = json.load(open(R + path))["_macro"]
        x, y = m["reduction"] * 100, m["acc_diff"] * 100
        ax.scatter([x], [y], s=170, color=col, marker=mk, zorder=3)
        ys = "0.0" if abs(y) < 0.05 else f"{y:+.1f}"
        ax.annotate(f"{label}\n{x:.0f}% fewer, {ys} pts", (x, y), textcoords="offset points", xytext=off,
                    fontsize=11.5, color="#222", va="center")
    ax.set_xlim(0, 42)
    ax.set_ylim(-4.6, 1.2)
    ax.set_xlabel("fewer thinking tokens than Qwen4-35B-A3B at high effort (%)", fontsize=12.5)
    ax.set_ylabel("accuracy change (points)", fontsize=12.5)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.suptitle("We tried to teach Qwen4 to think less. All three models failed our own rule.",
                 fontsize=17, fontweight="bold", x=0.06, ha="left", y=0.97)
    ax.set_title("Red: our models. Green: the base model with its built-in effort setting turned down.",
                 fontsize=12.5, loc="left", color="#444", pad=10)
    fig.text(0.06, 0.015, "Pre-registered. Average of three benchmarks per point. "
             "github.com/CarlKho-Minerva/qwen4-short-thinking", fontsize=10, color="#666")
    fig.tight_layout(rect=(0.02, 0.04, 0.98, 0.93))
    fig.savefig(sys.argv[1], facecolor=fig.get_facecolor())
    print("wrote", sys.argv[1])


if __name__ == "__main__":
    main()
