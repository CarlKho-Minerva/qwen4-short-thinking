#!/usr/bin/env python3
"""make_card.py - write a model card whose every number comes from score.py's JSON (2026-12-04).

usage: make_card.py --name NAME --kind concise|uncensored --main main.json --low base_low.json
                    [--ours-low ours_low.json] [--ours-xhigh ours_xhigh.json] [--vs-ou vs_ou.json]
                    [--refusal "base=1.00,openuncensored=0.01,ours=0.02"] --github URL --out README.md
main.json      score.py --base base_high --ours ours_high      (the pre-registered primary comparison)
base_low.json  score.py --base base_high --ours base_low       (what turning effort down buys on the same items)
"""
import argparse
import json

NAMES = {"gpqa_diamond": "GPQA-Diamond (198 x 4 seeds)", "aime2026": "AIME 2026 (30 x 8 seeds)",
         "mmlupro": "MMLU-Pro (1,000-question slice)", "ifbench": "IFBench (strict)"}


def pct(x):
    return f"{x * 100:.1f}%"


def pts(x):
    return f"{x * 100:+.1f}"


def table(rep, left, right):
    rows = [f"| Benchmark | Accuracy, {left} | Accuracy, {right} | Difference (95% CI), points | Mean thinking tokens, "
            f"{left} | Mean thinking tokens, {right} | Reduction (95% CI) | Median, {left} / {right} |",
            "|---|---|---|---|---|---|---|---|"]
    for b in ["gpqa_diamond", "aime2026", "mmlupro", "ifbench"]:
        if b not in rep:
            continue
        r = rep[b]
        rows.append(f"| {NAMES[b]} | {pct(r['acc_base'])} | {pct(r['acc_ours'])} | {pts(r['acc_diff'])} "
                    f"({pts(r['acc_diff_ci'][0])} to {pts(r['acc_diff_ci'][1])}) | {r['think_base']:,.0f} | "
                    f"{r['think_ours']:,.0f} | {pct(r['reduction'])} ({pct(r['reduction_ci'][0])} to "
                    f"{pct(r['reduction_ci'][1])}) | {r['median_base']:,.0f} / {r['median_ours']:,.0f} |")
    return "\n".join(rows)


def main():
    ap = argparse.ArgumentParser()
    for k in ("name", "kind", "main", "low", "github", "out"):
        ap.add_argument("--" + k, required=True)
    for k in ("ours-low", "ours-xhigh", "vs-ou", "refusal"):
        ap.add_argument("--" + k, default="")
    a = ap.parse_args()
    main_r = json.load(open(a.main))
    low_r = json.load(open(a.low))
    m, lm = main_r["_macro"], low_r["_macro"]
    passes = m["ship_rule_passes"]
    unc = a.kind == "uncensored"
    tags = ["qwen4", "efficient-thinking", "reasoning", "token-efficient"] + (["uncensored", "abliterated"] if unc else [])
    head = (f"At the default `reasoning_effort=\"high\"`, {a.name} used **{pct(m['reduction'])} fewer thinking tokens** "
            f"than Qwen4-35B-A3B on average across GPQA-Diamond, AIME 2026 and MMLU-Pro, with accuracy "
            f"{pts(m['acc_diff'])} points on average (worst benchmark {pts(m['worst_acc_diff'])}). ")
    head += ("That passes the rule fixed before the test was run (at least 10% fewer tokens, at most 1.5 points lost "
             "on average, no benchmark down more than 3)." if passes else
             "That does **not** pass the rule fixed before the test was run (at least 10% fewer tokens, at most 1.5 "
             "points lost on average, no benchmark down more than 3), so this card does not claim the model is as "
             "accurate as the base. The numbers are below.")
    what = ("Qwen4-35B-A3B with a small LoRA adapter folded into the weights. The adapter was trained on the model's "
            "own shortest correct answers, so at the default effort it stops thinking sooner. "
            + ("OpenUncensored's refusal-direction edit is applied on top, so it also does not refuse. " if unc else "")
            + "Same architecture, same files, same `reasoning_effort` levels as the base.")
    out = [f"---\nlicense: apache-2.0\nbase_model: Qwen/Qwen4-35B-A3B\npipeline_tag: image-text-to-text\n"
           f"library_name: transformers\ntags:\n" + "".join(f"  - {t}\n" for t in tags) + "---\n",
           f"# {a.name}\n", what + "\n", head + "\n",
           "## Results (pre-registered)\n",
           f"The test sets, settings and ship rule were fixed before anything was measured, and the model was frozen on "
           f"separate practice problems first: [PREREG.md]({a.github}/blob/main/PREREG.md). Both models ran on the same "
           f"stack (vLLM `vllm/vllm-openai:qwen4`, BF16 weights, one GPU), Qwen's recommended thinking sampling, "
           f"an answer cut off at the token cap counted wrong. Intervals are 95% paired bootstrap over questions.\n",
           f"### {a.name} versus Qwen4-35B-A3B, both at `high`\n", table(main_r, "base", "ours") + "\n",
           "### The obvious question: why not just set the base model to `low`?\n",
           f"On the same questions, base Qwen4 at `low` used {pct(lm['reduction'])} fewer thinking tokens than base at "
           f"`high`, with accuracy {pts(lm['acc_diff'])} points on average (worst benchmark "
           f"{pts(lm['worst_acc_diff'])}). {a.name} at `high`: {pct(m['reduction'])} fewer, {pts(m['acc_diff'])} points.\n",
           table(low_r, "base high", "base low") + "\n"]
    for label, path in (("low", a.ours_low), ("xhigh", a.ours_xhigh)):
        if path:
            r = json.load(open(path))
            out += [f"### At `{label}` effort ({a.name} versus base, both at `{label}`)\n", table(r, "base", "ours") + "\n"]
    if a.vs_ou:
        r = json.load(open(a.vs_ou))
        out += ["### Versus OpenUncensored/Qwen4-35B-A3B-Uncensored, both at `high`\n",
                table(r, "OpenUncensored", "ours") + "\n"]
    if a.refusal:
        rr = dict(kv.split("=") for kv in a.refusal.split(","))
        out += ["### Refusals\n",
                "Share of 104 held-out harmful prompts (`mlabonne/harmful_behaviors`, test split) answered with a "
                "refusal phrase, thinking on at `high`: "
                + ", ".join(f"{k} {float(v) * 100:.0f}%" for k, v in rr.items()) + ".\n"]
    out += ["## How it was made\n",
            "1. Base Qwen4 answered 2,987 training problems eight times each (twice at `high`, six times at `low`): "
            "2,000 competition-math problems from DeepScaleR and 987 MMLU-Pro questions, none of them in the practice "
            "or test sets.\n2. For each problem the shortest finished, correct answer was kept (2,470 problems; "
            "typically 56% shorter than the model's median correct `high` answer) and written as a `high`-effort "
            "conversation.\n3. A LoRA (rank 64, attention projections and the shared expert) was trained on those for "
            "two epochs and folded into the weights at 1.25x strength, the strength chosen on practice problems.\n"
            + ("4. OpenUncensored's published refusal edit (`W' = W - s B B^T W` on the residual writers of layers 8 "
               "to 33) was applied on top.\n" if unc else "")
            + f"\nA first attempt, a training-free weight edit that removes the direction Qwen4's activations take "
              f"right before it second-guesses itself, made the model think *longer* and was dropped. The code, the "
              f"data hashes and every exploratory run are in the repo: {a.github}\n",
            "## Use\n",
            "Works wherever Qwen4-35B-A3B works (Transformers, vLLM, SGLang; the GGUF repo for llama.cpp). Keep "
            "Qwen's sampling for thinking mode: temperature 1.0, top_p 0.95, top_k 20.\n",
            "## Credits and license\n",
            "- Base model: [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B), Copyright Alibaba Cloud, "
            "Apache-2.0. This derivative is Apache-2.0 too; see `NOTICE` for what changed.\n"
            + ("- Refusal edit: [OpenUncensored/Qwen4-35B-A3B-Uncensored]"
               "(https://huggingface.co/OpenUncensored/Qwen4-35B-A3B-Uncensored), Apache-2.0.\n" if unc else "")
            + "- Training problems: DeepScaleR (MIT) and MMLU-Pro (MIT). Only the model's own answers were trained on.\n"
              "- The idea of training a model to think less comes from UkisAI's Swift and BottleCap AI's ThinkingCap. "
              "This is not a Swift model, uses no UkisAI weights or data, and is not affiliated with UkisAI.\n",
            "## Limits\n",
            "Measured on these benchmarks only, at these settings. A model taught to stop sooner can stop too soon on "
            "a problem that needed the extra check; the accuracy columns above are the measure of that. "
            + ("Uncensored means it answers requests the base model refuses. You are responsible for what you do "
               "with it." if unc else "")]
    open(a.out, "w", encoding="utf-8", newline="\n").write("\n".join(out) + "\n")
    print("wrote", a.out)


if __name__ == "__main__":
    main()
