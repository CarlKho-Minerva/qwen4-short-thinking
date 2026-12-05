---
license: apache-2.0
base_model: Qwen/Qwen4-35B-A3B
pipeline_tag: image-text-to-text
library_name: transformers
tags:
  - qwen4
  - efficient-thinking
  - reasoning
  - token-efficient
---

# Qwen4-35B-A3B-TLDR

Qwen4-35B-A3B with a small LoRA adapter folded into the weights. A few runaway answers hold most of Qwen4's thinking tokens, so the adapter was trained on the model's own answers with the runaway ones cut at the point where the model already had the right answer. Normal answers were left alone. Same architecture, same files, same `reasoning_effort` levels as the base.

At the default `reasoning_effort="high"`, Qwen4-35B-A3B-TLDR used **15.9% fewer thinking tokens** than Qwen4-35B-A3B on average across SuperGPQA (hard), HMMT February 2026 and MMLU-Pro, with accuracy -2.0 points on average (worst benchmark -5.3). That does **not** pass the rule fixed before the test was run (at least 10% fewer tokens, at most 1.5 points lost on average, no benchmark down more than 3), so this card does not claim the model is as accurate as the base. The numbers are below.

## Results (pre-registered)

The test set, settings and ship rule were fixed in public before anything was measured on it, and the model was frozen on separate practice problems first: [PREREG.md](https://github.com/CarlKho-Minerva/qwen4-short-thinking/blob/main/PREREG.md). **This is the third model we tested.** The first two failed our rule on our first test set (one lost 3.4 points of accuracy; one kept the accuracy and cut only 8.1%), and both results are in that file. Because that test set had been used twice, we registered a fresh one for this model, and the headline numbers are from the fresh one. The old test set's numbers are below too. Both models ran on the same stack (vLLM `vllm/vllm-openai:qwen4`, BF16 weights, one GPU), Qwen's recommended thinking sampling, an answer cut off at the token cap counted wrong. Intervals are 95% paired bootstrap over questions.

### Qwen4-35B-A3B-TLDR versus Qwen4-35B-A3B, both at `high` (fresh test set, first look)

| Benchmark | Accuracy, base | Accuracy, ours | Difference (95% CI), points | Mean thinking tokens, base | Mean thinking tokens, ours | Reduction (95% CI) | Median, base / ours |
|---|---|---|---|---|---|---|---|
| SuperGPQA, hard (500 x 2 seeds) | 63.2% | 62.4% | -0.8 (-2.8 to +1.1) | 9,251 | 7,259 | 21.5% (13.7% to 29.1%) | 1,614 / 1,468 |
| HMMT Feb 2026 (33 x 8 seeds) | 87.1% | 81.8% | -5.3 (-9.5 to -1.1) | 20,829 | 18,771 | 9.9% (3.7% to 17.1%) | 10,680 / 9,265 |
| MMLU-Pro (second 1,000-question slice) | 85.1% | 85.2% | +0.1 (-1.4 to +1.6) | 1,298 | 1,087 | 16.2% (2.7% to 28.0%) | 164 / 190 |

### The same comparison on our first test set (third model to see these questions)

Average of the three accuracy benchmarks: 20.5% fewer thinking tokens, accuracy -0.5 points (worst benchmark -0.8). By the same rule this passes.

| Benchmark | Accuracy, base | Accuracy, ours | Difference (95% CI), points | Mean thinking tokens, base | Mean thinking tokens, ours | Reduction (95% CI) | Median, base / ours |
|---|---|---|---|---|---|---|---|
| GPQA-Diamond (198 x 4 seeds) | 87.2% | 86.5% | -0.8 (-2.9 to +1.4) | 7,008 | 4,713 | 32.7% (22.3% to 41.5%) | 994 / 983 |
| AIME 2026 (30 x 8 seeds) | 92.5% | 91.7% | -0.8 (-4.6 to +2.9) | 12,537 | 11,050 | 11.9% (4.0% to 21.9%) | 3,853 / 3,442 |
| MMLU-Pro (1,000-question slice) | 85.9% | 86.0% | +0.1 (-1.3 to +1.5) | 1,190 | 990 | 16.8% (2.7% to 29.0%) | 186 / 175 |
| IFBench (strict) | 45.3% | 43.0% | -2.3 (-7.0 to +2.3) | 7,310 | 6,684 | 8.6% (-0.0% to 16.2%) | 2,603 / 2,668 |

### The obvious question: why not just set the base model to `low`?

On the same questions, base Qwen4 at `low` used 22.5% fewer thinking tokens than base at `high`, with accuracy -1.3 points on average (worst benchmark -1.9). Qwen4-35B-A3B-TLDR at `high`: 15.9% fewer, -2.0 points.

| Benchmark | Accuracy, base high | Accuracy, base low | Difference (95% CI), points | Mean thinking tokens, base high | Mean thinking tokens, base low | Reduction (95% CI) | Median, base high / base low |
|---|---|---|---|---|---|---|---|
| SuperGPQA, hard (500 x 2 seeds) | 63.2% | 62.9% | -0.3 (-2.6 to +2.0) | 9,251 | 6,596 | 28.7% (21.6% to 35.5%) | 1,614 / 956 |
| HMMT Feb 2026 (33 x 8 seeds) | 87.1% | 85.2% | -1.9 (-4.5 to +0.8) | 20,829 | 20,990 | -0.8% (-7.1% to 7.1%) | 10,680 / 10,284 |
| MMLU-Pro (second 1,000-question slice) | 85.1% | 83.3% | -1.8 (-3.4 to -0.2) | 1,298 | 784 | 39.6% (27.3% to 51.1%) | 164 / 94 |

### At `low` effort (Qwen4-35B-A3B-TLDR versus base, both at `low`)

| Benchmark | Accuracy, base | Accuracy, ours | Difference (95% CI), points | Mean thinking tokens, base | Mean thinking tokens, ours | Reduction (95% CI) | Median, base / ours |
|---|---|---|---|---|---|---|---|
| SuperGPQA, hard (500 x 2 seeds) | 62.9% | 61.3% | -1.6 (-4.0 to +0.8) | 6,596 | 5,410 | 18.0% (8.8% to 26.2%) | 956 / 951 |
| HMMT Feb 2026 (33 x 8 seeds) | 85.2% | 82.2% | -3.0 (-8.0 to +1.5) | 20,990 | 15,960 | 24.0% (16.1% to 31.9%) | 10,284 / 7,314 |
| MMLU-Pro (second 1,000-question slice) | 83.3% | 84.7% | +1.4 (-0.4 to +3.2) | 784 | 680 | 13.4% (-6.4% to 29.2%) | 94 / 90 |

## How it was made

1. Base Qwen4 answered 2,987 training problems at `high` effort: 2,000 competition-math problems from DeepScaleR and 987 MMLU-Pro questions, none of them in the practice or test sets.
2. Correct answers under 4,000 thinking tokens were kept exactly as they were. Longer ones were cut at the earliest step after which the model, made to answer right there three times, was right three times.
3. A LoRA (rank 64, attention projections and the shared expert) was trained on those 2,780 answers for two epochs and folded into the weights at 1.05x strength, the strength chosen on practice problems.

What did not work: a training-free weight edit that removes the direction Qwen4's activations take right before it second-guesses itself made the model think *longer*; training on the model's shortest correct answers cut 35% of the thinking and 3.4 points of accuracy. The code, the data hashes and every exploratory run are in the repo: https://github.com/CarlKho-Minerva/qwen4-short-thinking

## Use

Works wherever Qwen4-35B-A3B works (Transformers, vLLM, SGLang; the GGUF repo for llama.cpp). Keep Qwen's sampling for thinking mode: temperature 1.0, top_p 0.95, top_k 20.

## Credits and license

- Base model: [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B), Copyright Alibaba Cloud, Apache-2.0. This derivative is Apache-2.0 too; see `NOTICE` for what changed.
- Training problems: DeepScaleR (MIT) and MMLU-Pro (MIT). Only the model's own answers were trained on.
- The idea of training a model to think less comes from UkisAI's Swift and BottleCap AI's ThinkingCap. This is not a Swift model, uses no UkisAI weights or data, and is not affiliated with UkisAI.

## Limits

Measured on these benchmarks only, at these settings. A model taught to stop sooner can stop too soon on a problem that needed the extra check; the accuracy columns above are the measure of that. 
