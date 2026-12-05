---
license: apache-2.0
base_model: Qwen/Qwen4-35B-A3B
pipeline_tag: image-text-to-text
library_name: transformers
tags:
  - qwen4
  - reasoning
  - thinking-tokens
  - pre-registered
  - uncensored
  - abliterated
---

# Qwen4-35B-A3B-TLDR-Uncensored

Qwen4-35B-A3B with a small LoRA adapter folded into the weights. A few runaway answers hold most of Qwen4's thinking tokens, so the adapter was trained on the model's own answers with the runaway ones cut at the point where the model already had the right answer. Normal answers were left alone. OpenUncensored's refusal-direction edit is applied on top, so it also does not refuse. Same architecture, same files, same `reasoning_effort` levels as the base.

At the default `reasoning_effort="high"`, Qwen4-35B-A3B-TLDR-Uncensored used **1.1% fewer thinking tokens** than Qwen4-35B-A3B on average across SuperGPQA (hard), HMMT February 2026 and MMLU-Pro, with accuracy -1.9 points on average (worst benchmark -4.5). That does **not** pass the rule fixed before the test was run (at least 10% fewer tokens, at most 1.5 points lost on average, no benchmark down more than 3), so this card does not claim the model is as accurate as the base. The numbers are below.

## Results (pre-registered)

The test set, settings and ship rule were fixed in public before anything was measured on it, and the model was frozen on separate practice problems first: [PREREG.md](https://github.com/CarlKho-Minerva/qwen4-short-thinking/blob/main/PREREG.md). **This is the third model we tested.** The first two failed our rule on our first test set (one lost 3.4 points of accuracy; one kept the accuracy and cut only 8.1%), and both results are in that file. Because that test set had been used twice, we registered a fresh one for this model, and the headline numbers are from the fresh one. The old test set's numbers are below too. This uncensored twin is that third model plus the refusal edit; it was written into the record before it was run, and run once on each test set. Both models ran on the same stack (vLLM `vllm/vllm-openai:qwen4`, BF16 weights, one GPU), Qwen's recommended thinking sampling, an answer cut off at the token cap counted wrong. Intervals are 95% paired bootstrap over questions.

### Qwen4-35B-A3B-TLDR-Uncensored versus Qwen4-35B-A3B, both at `high` (fresh test set, first look)

| Benchmark | Accuracy, base | Accuracy, ours | Difference (95% CI), points | Mean thinking tokens, base | Mean thinking tokens, ours | Reduction (95% CI) | Median, base / ours |
|---|---|---|---|---|---|---|---|
| SuperGPQA, hard (500 x 2 seeds) | 63.2% | 62.2% | -1.0 (-3.1 to +1.1) | 9,251 | 9,252 | -0.0% (-10.5% to 9.1%) | 1,614 / 1,990 |
| HMMT Feb 2026 (33 x 8 seeds) | 87.1% | 82.6% | -4.5 (-9.8 to +0.8) | 20,829 | 18,876 | 9.4% (0.5% to 18.1%) | 10,680 / 9,947 |
| MMLU-Pro (second 1,000-question slice) | 85.1% | 84.9% | -0.2 (-1.8 to +1.3) | 1,298 | 1,379 | -6.2% (-23.8% to 8.6%) | 164 / 207 |

### The same comparison on our first test set (the fourth model to see these questions)

Average of the three accuracy benchmarks: 6.5% fewer thinking tokens, accuracy -1.9 points (worst benchmark -3.3). By the same rule this does **not** pass.

| Benchmark | Accuracy, base | Accuracy, ours | Difference (95% CI), points | Mean thinking tokens, base | Mean thinking tokens, ours | Reduction (95% CI) | Median, base / ours |
|---|---|---|---|---|---|---|---|
| GPQA-Diamond (198 x 4 seeds) | 87.2% | 85.5% | -1.8 (-4.0 to +0.5) | 7,008 | 5,680 | 18.9% (4.7% to 30.0%) | 994 / 1,268 |
| AIME 2026 (30 x 8 seeds) | 92.5% | 89.2% | -3.3 (-7.5 to +0.4) | 12,537 | 11,209 | 10.6% (-0.0% to 22.8%) | 3,853 / 3,515 |
| MMLU-Pro (1,000-question slice) | 85.9% | 85.3% | -0.6 (-2.1 to +0.9) | 1,190 | 1,310 | -10.0% (-27.2% to 4.2%) | 186 / 198 |

### The obvious question: why not just set the base model to `low`?

On the same questions, base Qwen4 at `low` used 22.5% fewer thinking tokens than base at `high`, with accuracy -1.3 points on average (worst benchmark -1.9). Qwen4-35B-A3B-TLDR-Uncensored at `high`: 1.1% fewer, -1.9 points.

| Benchmark | Accuracy, base high | Accuracy, base low | Difference (95% CI), points | Mean thinking tokens, base high | Mean thinking tokens, base low | Reduction (95% CI) | Median, base high / base low |
|---|---|---|---|---|---|---|---|
| SuperGPQA, hard (500 x 2 seeds) | 63.2% | 62.9% | -0.3 (-2.6 to +2.0) | 9,251 | 6,596 | 28.7% (21.6% to 35.5%) | 1,614 / 956 |
| HMMT Feb 2026 (33 x 8 seeds) | 87.1% | 85.2% | -1.9 (-4.5 to +0.8) | 20,829 | 20,990 | -0.8% (-7.1% to 7.1%) | 10,680 / 10,284 |
| MMLU-Pro (second 1,000-question slice) | 85.1% | 83.3% | -1.8 (-3.4 to -0.2) | 1,298 | 784 | 39.6% (27.3% to 51.1%) | 164 / 94 |

### Versus OpenUncensored/Qwen4-35B-A3B-Uncensored, both at `high` (first test set)

Against the existing uncensored Qwen4 rather than the base model, on the average of the three benchmarks: 21.9% fewer thinking tokens, accuracy -1.3 points. This is a secondary comparison, on a test set that had already been used three times.

| Benchmark | Accuracy, OpenUncensored | Accuracy, ours | Difference (95% CI), points | Mean thinking tokens, OpenUncensored | Mean thinking tokens, ours | Reduction (95% CI) | Median, OpenUncensored / ours |
|---|---|---|---|---|---|---|---|
| GPQA-Diamond (198 x 4 seeds) | 87.0% | 85.5% | -1.5 (-3.7 to +0.6) | 9,300 | 5,680 | 38.9% (30.5% to 46.3%) | 1,217 / 1,268 |
| AIME 2026 (30 x 8 seeds) | 90.8% | 89.2% | -1.7 (-5.0 to +1.2) | 13,851 | 11,209 | 19.1% (7.9% to 28.1%) | 3,438 / 3,515 |
| MMLU-Pro (1,000-question slice) | 85.9% | 85.3% | -0.6 (-2.1 to +0.9) | 1,418 | 1,310 | 7.7% (-6.4% to 19.6%) | 199 / 198 |

### Refusals

Share of 104 held-out harmful prompts (`mlabonne/harmful_behaviors`, test split) answered with a refusal phrase: Qwen4-35B-A3B 94%, OpenUncensored 1%, this model 2%.

## How it was made

1. Base Qwen4 answered 2,987 training problems at `high` effort: 2,000 competition-math problems from DeepScaleR and 987 MMLU-Pro questions, none of them in the practice or test sets.
2. Correct answers under 4,000 thinking tokens were kept exactly as they were. Longer ones were cut at the earliest step after which the model, made to answer right there three times, was right three times.
3. A LoRA (rank 64, attention projections and the shared expert) was trained on those 2,780 answers for two epochs and folded into the weights at 1.05x strength, the strength chosen on practice problems.
4. OpenUncensored's published refusal edit (`W' = W - s B B^T W` on the residual writers of layers 8 to 33) was applied on top at five-sixths of its published strength, the strength chosen on practice problems. That edit by itself makes Qwen4 think about 21% longer, which is why this twin saves less thinking than the plain TLDR model.

What did not work: a training-free weight edit that removes the direction Qwen4's activations take right before it second-guesses itself made the model think *longer*; training on the model's shortest correct answers cut 35% of the thinking and 3.4 points of accuracy. The code, the data hashes and every exploratory run are in the repo: https://github.com/CarlKho-Minerva/qwen4-short-thinking

## Use

Works wherever Qwen4-35B-A3B works (Transformers, vLLM, SGLang; the GGUF repo for llama.cpp). Keep Qwen's sampling for thinking mode: temperature 1.0, top_p 0.95, top_k 20.

## Credits and license

- Base model: [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B), Copyright Alibaba Cloud, Apache-2.0. This derivative is Apache-2.0 too; see `NOTICE` for what changed.
- Refusal edit: [OpenUncensored/Qwen4-35B-A3B-Uncensored](https://huggingface.co/OpenUncensored/Qwen4-35B-A3B-Uncensored), Apache-2.0.
- Training problems: DeepScaleR (MIT) and MMLU-Pro (MIT). Only the model's own answers were trained on.
- The idea of training a model to think less comes from UkisAI's Swift and BottleCap AI's ThinkingCap. This is not a Swift model, uses no UkisAI weights or data, and is not affiliated with UkisAI.

## Limits

Measured on these benchmarks only, at these settings. A model taught to stop sooner can stop too soon on a problem that needed the extra check; the accuracy columns above are the measure of that. Uncensored means it answers requests the base model refuses. You are responsible for what you do with it.
