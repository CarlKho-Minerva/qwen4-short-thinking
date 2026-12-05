#!/usr/bin/env python3
"""make_fig.py - the paper's one figure: thinking saved against accuracy lost, every arm on every test set (2026-12-04).

x = percent fewer mean thinking tokens than the base model at high effort (macro over the three accuracy benchmarks)
y = accuracy change in points (macro over the same three)
One mark per arm per test set, read from ../results/*.json. The shaded corner is the part of the ship rule that these
two axes can show (at least 10% fewer tokens, at most 1.5 points lost on average); the third condition (no benchmark
down more than 3 points) cannot be drawn here, so a filled mark means all three numbers were met and a hollow one
means at least one was not. Colour and shape follow the arm, never the test set; the test set is in the label.

Palette: slots 1 to 4 of the dataviz skill's default categorical palette, validated for the light surface
(validate_palette.js: all checks pass; the two lighter hues carry a contrast warning, answered by the direct labels
and by Table 1, which holds the same numbers).

usage: python make_fig.py     -> fig_tradeoff.pdf, fig_tradeoff.png
"""
import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "..", "results")

BLUE, ORANGE, AQUA, YELLOW = "#2a78d6", "#eb6834", "#1baf7a", "#eda100"
INK, MUTED, GRID = "#1f1f1e", "#6b6a64", "#e4e3de"

# file, colour, marker, label, label offset in points (dx, dy), horizontal alignment
POINTS = [
    ("attempt1/main_concise.json",       ORANGE, "o", "Attempt 1, set A",              (-9, 0), "right"),
    ("attempt2/main_tail.json",          BLUE,   "s", "Attempt 2, set A",              (5, 10), "right"),
    ("attempt3/main_tldr_B.json",        AQUA,   "^", "Attempt 3, set B (deciding)",   (9, -9), "left"),
    ("attempt3/main_tldr_A.json",        AQUA,   "^", "Attempt 3, set A (third look)", (9, 8), "left"),
    ("attempt1/base_low_vs_high.json",   YELLOW, "D", "Base at low effort, set A",     (10, 5), "left"),
    ("attempt3/B_base_low_vs_high.json", YELLOW, "D", "Base at low effort, set B",     (10, -15), "left"),
]
MIN_CUT, MAX_LOSS = 10.0, -1.5  # the ship rule's first two numbers (PREREG.md)


def main():
    plt.rcParams.update({"font.family": "serif", "font.size": 9, "axes.edgecolor": MUTED, "axes.linewidth": 0.6,
                         "pdf.fonttype": 42})
    fig, ax = plt.subplots(figsize=(6.5, 3.5))
    xmax, ymin, ymax = 42.0, -4.2, 1.0
    ax.fill_between([MIN_CUT, xmax], MAX_LOSS, ymax, color="#dcefe6", zorder=0, linewidth=0)
    ax.text(xmax - 0.6, ymax - 0.15, "at least 10% fewer tokens and\nat most 1.5 points lost on average",
            ha="right", va="top", fontsize=8, color=MUTED, linespacing=1.3)
    ax.axhline(0, color=MUTED, linewidth=0.6, zorder=1)
    ax.axvline(MIN_CUT, color=MUTED, linewidth=0.6, linestyle=(0, (3, 3)), zorder=1)
    ax.axhline(MAX_LOSS, color=MUTED, linewidth=0.6, linestyle=(0, (3, 3)), zorder=1)
    for rel, colour, marker, label, (dx, dy), ha in POINTS:
        path = os.path.join(RES, rel)
        if not os.path.exists(path):
            sys.exit(f"FAIL: {path} is missing")
        m = json.load(open(path, encoding="utf-8"))["_macro"]
        x, y = 100 * m["reduction"], 100 * m["acc_diff"]
        met = m["ship_rule_passes"]
        ax.plot([x], [y], marker=marker, markersize=8, linestyle="none", zorder=3,
                markerfacecolor=colour if met else "white", markeredgecolor=colour, markeredgewidth=1.8)
        ax.annotate(label, (x, y), xytext=(dx, dy), textcoords="offset points", ha=ha, va="center",
                    fontsize=8.5, color=INK, zorder=4)
    ax.set_xlim(0, xmax)
    ax.set_ylim(ymin, ymax)
    ax.set_xlabel("Fewer thinking tokens than the base model at high effort (%, mean of three benchmarks)")
    ax.set_ylabel("Accuracy change (points,\nmean of three benchmarks)")
    ax.grid(color=GRID, linewidth=0.5, zorder=0)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.tick_params(colors=MUTED, labelcolor=INK, length=3)
    fig.tight_layout()
    fig.savefig(os.path.join(HERE, "fig_tradeoff.pdf"))
    fig.savefig(os.path.join(HERE, "fig_tradeoff.png"), dpi=200)
    print("wrote fig_tradeoff.pdf and fig_tradeoff.png")


if __name__ == "__main__":
    main()
