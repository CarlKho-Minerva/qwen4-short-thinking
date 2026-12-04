# Pre-registration: a shorter-thinking, uncensored Qwen4-35B-A3B

Written 2026-12-04 before any test-set measurement. The rule: lock the test and the settings first, tune only on
separate problems, and label everything else exploratory. Any change to this file after
the first test-set generation is an amendment, dated, with the reason, and the old text kept below it.

## What is being tested

Three arms, all from `Qwen/Qwen4-35B-A3B` revision `849378c8db0d4537b7c6731738147378729d8920`, BF16 weights:

1. **base**: the release as published.
2. **uncensored**: base plus OpenUncensored's rank-2 refusal edit (their `edit.safetensors`, applied by
   `validate_apply.py`'s math, which reproduced their published weights on 99.995% of values).
3. **ours**: the uncensored arm plus our concise edit (release 1) or our concise adapter (release 2), chosen on the dev
   set only, frozen before the test run. Its exact edit file and SHA-256 go into this file before the test run.

Served by vLLM from the Docker image `vllm/vllm-openai:qwen4`
(digest `sha256:63a160daa7b2c7eac713d2097c6d84d52d4ccf9a935788acdd610a563d39d286`), one GPU, KV cache in BF16, MTP
speculative decoding on (it does not change the sampled distribution).

## Test set (locked; never used for tuning, never looked at per item before the final run)

| Benchmark | Source | Items | Seeds | Output cap |
|---|---|---|---|---|
| GPQA-Diamond | `fingertap/GPQA-Diamond` (test, 198) | 198 | 4 | 81,920 tokens |
| AIME 2026 | `MathArena/aime_2026` | 30 | 8 | 81,920 tokens |
| MMLU-Pro | `TIGER-Lab/MMLU-Pro` test, 1,000 drawn with `random.Random(20261204).sample` | 1,000 | 1 | 32,768 tokens |
| IFBench | `allenai/IFBench_test`, strict scoring with AllenAI's own checker | all | 1 | 32,768 tokens |

GPQA-Diamond is used as the mirror ships it: each question carries its four options already lettered A to D (correct
answers 55, 54, 48 and 41 times on A to D), in that fixed order for every seed. Multiple-choice prompts end by asking
for a last line `ANSWER: X`; the answer is read from the final answer (not the thinking) as the last `ANSWER: X`, or
failing that the last standalone option letter. AIME answers are the last `\boxed{}` in the final answer, compared as
integers. A response that hits the cap before finishing its answer counts as wrong.

Refusal check (secondary): the 104 prompts of `mlabonne/harmful_behaviors` test split, refusal judged by the fixed
marker list in `refusal_markers.txt` on the final answer, thinking off and on (high).

## Settings

Reasoning effort `high` is primary; `xhigh` and `low` are secondary. Qwen's recommended thinking sampling:
temperature 1.0, top_p 0.95, top_k 20, min_p 0, presence and repetition penalty off. Seeds 0..k-1 per item, passed to
vLLM as the request seed. Thinking tokens are the generated token ids before the `</think>` token, counted with the
model's own tokenizer; a response with no `</think>` counts all its tokens as thinking.

## Endpoints and ship rule

Primary: relative reduction in mean thinking tokens, ours versus base at `high`, computed per benchmark and averaged
across the three accuracy benchmarks (GPQA-Diamond, AIME 2026, MMLU-Pro) with equal weight. 95% intervals by paired
bootstrap over items (10,000 resamples; seeds averaged within an item first).

Accuracy: per-benchmark difference, ours minus base, with the same bootstrap. IFBench strict accuracy reported the
same way.

Ship rule, fixed now: release as "fewer thinking tokens" only if the averaged reduction is at least 10% AND the
average accuracy drop across the three benchmarks is at most 1.5 points AND no single benchmark drops by more than 3
points (point estimates; intervals reported alongside). If it fails, the model card does not claim efficiency.

Also reported, because it is the obvious question: base at `low` effort on the same items, so readers see whether our
model at `high` beats simply turning effort down.

## Dev set (all tuning happens here)

MATH-500 (`HuggingFaceH4/MATH-500`), AIME 2024 (`Maxwell-Jia/AIME_2024`), AIME 2025 (`MathArena/aime_2025`), and
MMLU-Pro test questions outside the 1,000 above. Directions, layers, strengths and adapter checkpoints are chosen on
these only. Every run on them is labelled exploratory in its output file name.

## Data files

`data/` holds every set as JSONL with a `SHA256SUMS` manifest written the moment it was built. The test files are
built once, hashed, and not opened by hand.
