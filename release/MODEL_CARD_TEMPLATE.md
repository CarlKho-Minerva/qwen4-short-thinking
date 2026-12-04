---
license: apache-2.0
base_model: Qwen/Qwen4-35B-A3B
pipeline_tag: image-text-to-text
library_name: transformers
tags:
  - qwen4
  - uncensored
  - abliterated
  - efficient-thinking
  - reasoning
  - token-efficient
---

# {{NAME}}

Qwen4-35B-A3B with two weight edits and no training: OpenUncensored's refusal-direction removal, and a new edit that
removes the direction Qwen4's activations take right before it second-guesses itself ("Hmm", "Wait", "Actually",
"Alternatively", "Let me double-check"). Same architecture, same files, same `reasoning_effort` levels as the base.

{{HEADLINE: one sentence with the pre-registered result at reasoning_effort=high, filled from score.py only}}

## Results (pre-registered)

The test set, settings and ship rule were fixed before anything was measured: [PREREG.md]({{GITHUB}}/blob/main/PREREG.md).
Base and this model run on the same stack (vLLM `vllm/vllm-openai:qwen4`, BF16, one GPU), Qwen's recommended thinking
sampling, cut-off answers counted wrong. Intervals are 95% paired bootstrap over items.

{{RESULTS_TABLE: per benchmark, accuracy base / ours / difference [CI], mean and median thinking tokens base / ours,
reduction [CI]. From score.py --json, never typed by hand.}}

{{LOW_EFFORT_ROW: base at reasoning_effort=low on the same items, because that is the first thing a reader will ask}}

{{REFUSALS: refusal rate on the 104 held-out harmful prompts, base / OpenUncensored / ours}}

## How it was made

1. Qwen4 answered 1,160 practice problems (MATH-500, AIME 2024 and 2025, MMLU-Pro outside the test slice).
2. Its thinking was split into steps at blank lines. A step that opens like a re-check or a change of course is a
   "reflect" step; the rest are "exec" steps. At the blank line before each step we recorded the sum of the four
   hyper-connection streams after every layer.
3. Per layer, mean(reflect) minus mean(exec), with the shared mean direction projected out and made orthogonal to
   OpenUncensored's refusal basis, gives a unit direction r.
4. {{CHOSEN_EDIT: direction layer, layer band, strength s}} applied to every residual writer in the band
   (`linear_attn.out_proj`, `self_attn.o_proj`, `mlp.shared_expert.down_proj`, fused `mlp.experts.down_proj`):
   W' = W - s r r^T W on the 2048-wide hidden axis.
5. Chosen by a sweep on the practice problems only; the test set was run once afterwards.

Code, data hashes and every exploratory run: {{GITHUB}}.

## Credits

- Base model: [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B), Copyright Alibaba Cloud, Apache-2.0.
- Refusal edit: [OpenUncensored/Qwen4-35B-A3B-Uncensored](https://huggingface.co/OpenUncensored/Qwen4-35B-A3B-Uncensored), Apache-2.0, applied from their published `edit.safetensors`.
- Ideas: UkisAI's Swift (penalising overthinking markers), SEAL and Reflection Steering (reflection directions in activation space). No UkisAI weights are used. This is not a Swift model and is not affiliated with UkisAI.

## Limits

An edit that makes a model doubt itself less can also make it ship a wrong answer it would have caught. The
accuracy numbers above are the check on that, on these benchmarks only. Uncensored means it will answer requests
the base model refuses; you are responsible for how you use it.
