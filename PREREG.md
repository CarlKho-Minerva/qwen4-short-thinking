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

## Amendment 1 (2026-12-04, 13:48 PT)

Written before any test-set generation from our model, and before any sealed test output was opened or summarised.
The base arm (high, xhigh) is generated and sealed; the uncensored arm (high) and base (low) are generating. Every
choice below was made on the dev set only (files `exploratory_*`, `out/blend`, `out/final`).

1. **Release 1's weight edit is withdrawn.** On dev, removing the reflection direction from the residual writers made
   thinking 40 to 70% longer, flipping it tripled thinking and cut AIME accuracy from about 90% to 70%, and amplifying
   it changed nothing useful. It is not tested on the locked set.
2. **"Ours" is now a LoRA adapter trained on the model's own shortest correct answers** (release 2). Training pool:
   2,000 DeepScaleR problems and 987 MMLU-Pro questions that are in neither the dev nor the test set
   (`make_train_pool.py`; `data/SHA256SUMS_train`). Eight samples per problem (two at high effort, six at low), the
   shortest finished correct one kept, written as a high-effort conversation (`select_shortest.py`, 2,470 examples).
   Adapter "B": rank 64, learning rate 2e-4, 2 epochs, on the attention projections and the shared expert
   (`sft.py`). Adapter file SHA-256 `42e66d0045e6ee99f941ab8eade7c23e77c41ee683318cd37fd2dfac54422ce9`.
3. **Adapter strength 1.25, chosen on dev.** On the larger dev subset (240 AIME, 134 MATH level 5, 600 MMLU-Pro
   generations) against base at high: 1.0x cut mean thinking 37% (accuracy -0.3 points, macro over the three), 1.25x
   43% (+0.6), 1.5x 48% (-0.1, MMLU-Pro -2.7), 2.0x 65% (-3.5). Base at low: 37% (-1.1). 1.25x is frozen: the largest
   cut whose weakest benchmark stayed well inside the 3-point limit.
4. **Two arms from our side instead of one**, because on dev OpenUncensored's edit costs accuracy by itself:
   - **ours-concise** = base + adapter B at 1.25x. This is the arm the primary endpoint and the ship rule apply to.
   - **ours-uncensored** = ours-concise + OpenUncensored's refusal edit at a strength scale chosen on dev (refusal
     rate on `data/dev_refusal.jsonl`, 100 prompts from the train split of `mlabonne/harmful_behaviors`, none of
     the locked 104). The scale is recorded in Amendment 2 before that arm's test run. It is reported against base
     with the same ship rule, and also against the uncensored arm, with its refusal rate on the locked 104.
   Each published model carries only its own arm's numbers.
5. **IFBench** is scored strict as registered; loose prompt-level accuracy is reported beside it.
6. A variant trained on answers cut at the earliest sufficient step ("early exit", adapter D) cut thinking 68 to 84% on
   dev but dropped AIME accuracy to 68%; it is not tested on the locked set.

Everything above this amendment is unchanged.

## Amendment 2 (2026-12-04, 14:02 PT)

Written before any test-set generation from the ours-uncensored arm; no sealed output has been opened.
**ours-uncensored** = ours-concise (adapter B at 1.25x) + OpenUncensored's refusal edit at five-sixths of its
published strength (s = 1.25 where they use 1.5). Chosen on the larger dev subset and the 100 dev refusal prompts,
against base at high: adapter 1.25x with the edit at 5/6 cut mean thinking 39% with accuracy -0.1 points and 3% dev
refusals (base 100%); adapter 1.5x with the edit at full strength 42%, -2.2 points, 1%; adapter 1.5x with 5/6
36%, -3.3 points, 2%. The full-strength edit alone cost about 4 points on AIME on dev.

## Result 1 (2026-12-04, 14:20 PT): ours-concise failed the ship rule

Locked test, ours-concise (adapter B at 1.25x) versus base, both at `high` (files and hashes in `results/attempt1/`):

| Benchmark | Accuracy, base | Accuracy, ours | Difference (95% CI), points | Mean thinking tokens, base to ours | Reduction |
|---|---|---|---|---|---|
| GPQA-Diamond | 87.2% | 84.2% | -3.0 (-5.6 to -0.4) | 7,008 to 4,899 | 30.1% |
| AIME 2026 | 92.5% | 87.5% | -5.0 (-10.4 to -0.4) | 12,537 to 10,730 | 14.4% |
| MMLU-Pro | 85.9% | 83.6% | -2.3 (-4.0 to -0.7) | 1,190 to 481 | 59.6% |
| IFBench (strict) | 45.3% | 37.3% | -8.0 (-13.0 to -3.3) | 7,310 to 4,207 | 42.4% |

Macro over the three accuracy benchmarks: 34.7% fewer thinking tokens, accuracy -3.4 points, worst benchmark -5.0.
**The ship rule fails**, so no efficiency claim is made for this model and it is not published as an efficient model.
Base at `low` on the same items: 21.6% fewer thinking tokens than base at `high`, accuracy -1.1 points, which is a
better exchange rate than ours. The dev set had predicted +0.6 points for ours; it was wrong, and a harder dev
subset built afterwards (GPQA main minus Diamond, more AIME seeds) still predicted +0.8.

## Amendment 3 (2026-12-04, 15:10 PT): a second attempt on the same locked test, disclosed

Because Result 1 used the locked test once, anything tested on it from here on is a **second look** and is reported
as one. What changes, decided from dev data and the training pool only (no test item was read):

1. Finding: on dev, a few runaway answers hold most of the thinking tokens (on AIME the 15% of answers past 16,000
   tokens hold 71%; on the training pool the 13% of answers past 4,000 tokens hold 80%). Adapter B shortened the
   short answers instead.
2. New training set (`tail_trim.py`): the base model's own high-effort samples. Correct answers under 4,000 thinking
   tokens are kept unchanged (anchors). For longer ones, the thinking is cut at the earliest step after which the
   base model, forced to answer three times, is right three times; a long answer with no such point is kept whole if
   it was correct, else dropped. No low-effort sample is used.
3. The same ship rule, the same test files, the same settings, one model. The adapter strength is fixed at 1.0
   (no dev-tuned scaling this time, since dev accuracy did not predict test accuracy). The adapter's hash is
   recorded here before its test run.
4. The model card of anything published states that it was the second model evaluated on this test set and links
   Result 1.

## Amendment 3a (2026-12-04, 17:52 PT): the second model is frozen

Written before any test-set generation from this model. Adapter "T": trained by `sft.py` (rank 64, learning rate
2e-4, 2 epochs, 684 steps, sequences up to 24,000 tokens) on the tail-trim set built by `tail_trim.py` and
`combine_tail.py`: 2,780 examples (1,500 anchors kept unchanged, 1,029 long correct answers trimmed, 163 long wrong
answers trimmed to a point where the forced answer was right three times out of three, 88 long answers kept whole).
Training set SHA-256 `cea7af026e05cbc336380bc76f808b2cff554a36ed136662431529241edcbf78`. Adapter file
(`adapter_model.safetensors`) SHA-256 `c24f30cb7db23d71c950ab213f5aa5938ff5a758d8b91b753713bb181c88a8b1`, merged
into the base weights at strength 1.0. Arm name in the sealed files: `ours-tail`. Primary comparison: ours-tail at
`high` versus base at `high`; ours-tail at `low` versus base at `low` is secondary.

Exploratory, not tested on the locked set: scaling the output rows of six tokens that open a re-check ("Hmm",
"Wait" and the like) to 0.85 or 0.7 of their size. On dev it moved thinking by a few percent and at 0.7 cost about
7 points on AIME, so it is dropped.

## Result 2 (2026-12-04, 18:28 PT): ours-tail kept the accuracy and missed the 10% bar

Locked test, ours-tail (adapter T at 1.0) versus base, both at `high` (`results/attempt2/main_tail.json`). This was
the second model evaluated on this test set.

| Benchmark | Accuracy, base | Accuracy, ours | Difference (95% CI), points | Mean thinking tokens, base to ours | Reduction (95% CI) |
|---|---|---|---|---|---|
| GPQA-Diamond | 87.2% | 87.2% | +0.0 (-2.4 to +2.3) | 7,008 to 5,825 | 16.9% (5.1% to 28.2%) |
| AIME 2026 | 92.5% | 92.9% | +0.4 (-2.1 to +2.9) | 12,537 to 12,413 | 1.0% (-4.9% to 10.6%) |
| MMLU-Pro | 85.9% | 85.4% | -0.5 (-2.0 to +1.0) | 1,190 to 1,116 | 6.3% (-7.9% to 18.6%) |
| IFBench (strict) | 45.3% | 42.7% | -2.7 (-7.3 to +2.0) | 7,310 to 6,825 | 6.6% (-0.9% to 13.5%) |

Macro over the three accuracy benchmarks: 8.1% fewer thinking tokens, accuracy -0.0 points, worst benchmark -0.5.
**The ship rule fails** on the reduction (8.1% where the rule needs 10%), so no efficiency claim is made for this
model either. Its accuracy conditions held. Refusal rate on the locked 104 prompts: 95.2% (base 94.2%). Sealed file
hashes: aime `57d2460b...`, gpqa `1b91e474...`, mmlupro `1ecf4a81...`, ifbench `a7ae2f14...`, refusal `b5b9cad7...`
(full values in `results/attempt2/SEALED_SHA256SUMS`).

## Amendment 4 (2026-12-04, 18:31 PT): a fresh locked test set B for a third model

Written before any generation on test set B by any model. Test set A has now been used twice, so a third model
judged on it alone would be a third look. Test set B is new: none of its questions is in test set A, the dev sets
or the training pool, and no model has been run on it by us (`data_prep_b.py`, hashes in `data/SHA256SUMS_testb`).

| Benchmark | Source | Items | Seeds | Output cap |
|---|---|---|---|---|
| SuperGPQA, hard | `m-a-p/SuperGPQA`, `difficulty == "hard"`, 500 drawn with `random.Random(20261205).sample` | 500 | 2 | 81,920 tokens |
| HMMT February 2026 | `MathArena/hmmt_feb_2026` | 33 | 8 | 81,920 tokens |
| MMLU-Pro, second slice | `TIGER-Lab/MMLU-Pro` test, 1,000 drawn with `random.Random(20261205).sample` from the questions in none of test A, dev or the training pool | 1,000 | 1 | 32,768 tokens |

Everything else is as registered above: the serving stack, the sampling, how thinking tokens are counted, how
answers are read (HMMT answers are compared with `math_verify`, as on MATH-500), the bootstrap, and the ship rule
(at least 10% fewer thinking tokens averaged over the three benchmarks, at most 1.5 points of accuracy lost on
average, no benchmark down more than 3 points), ours versus base, both at `high`.

One model will be run on test set B. It is chosen on dev only, and its hash is recorded here before its run. It
passes only if it passes the ship rule on test set B. It is also run on test set A, where it is the third model
those questions have seen, and both tables go on the model card whatever they say. Base at `low` is reported on B
as well.

## Amendment 4a (2026-12-04, 19:19 PT): the third model is frozen

Written before any generation on test set B by this model; the base arm's test B files exist and are unopened and
unscored. The third model is adapter T (the same file as in Amendment 3a, SHA-256
`c24f30cb7db23d71c950ab213f5aa5938ff5a758d8b91b753713bb181c88a8b1`) merged into the base weights at strength 1.05.
Arm name in the sealed files: `tldr`.

How 1.05 was chosen, on dev only (the harder dev subset, against base at `high`, files `out/tscale*`): the adapter
at 1.0 cut mean thinking 9.5% with accuracy -0.2 points; 1.05, 23.2% and -1.0; 1.1, 27.4% and -2.1; 1.2, 46.9% and
-4.5; 1.5, 77% and -14.8. Result 2 says 1.0 is too weak for the 10% bar and 1.1 already costs more than the 1.5
points the rule allows on dev, so 1.05 is the one setting between them that was measured. The curve is steep, so
this is a real bet: the dev estimate has a margin of about a point either way.

## Result 3 (2026-12-04, 19:53 PT): the third model failed the ship rule on test set B

Test set B, first look: tldr (adapter T at 1.05) versus base, both at `high` (`results/attempt3/main_tldr_B.json`).

| Benchmark | Accuracy, base | Accuracy, ours | Difference (95% CI), points | Mean thinking tokens, base to ours | Reduction (95% CI) |
|---|---|---|---|---|---|
| SuperGPQA, hard | 63.2% | 62.4% | -0.8 (-2.8 to +1.1) | 9,251 to 7,259 | 21.5% (13.7% to 29.1%) |
| HMMT Feb 2026 | 87.1% | 81.8% | -5.3 (-9.5 to -1.1) | 20,829 to 18,771 | 9.9% (3.7% to 17.1%) |
| MMLU-Pro, second slice | 85.1% | 85.2% | +0.1 (-1.4 to +1.6) | 1,298 to 1,087 | 16.2% (2.7% to 28.0%) |

Macro: 15.9% fewer thinking tokens, accuracy -2.0 points, worst benchmark -5.3. **The ship rule fails** on accuracy
(the average loss is over 1.5 points and HMMT is down more than 3), so no efficiency claim is made for this model.

Base at `low` on the same items, against base at `high` (`results/attempt3/B_base_low_vs_high.json`): 22.5% fewer
thinking tokens, accuracy -1.3 points, worst benchmark -1.9. Turning the base model's own effort setting down
meets the numbers of our ship rule on this test set, and none of our three models did. On competition math the
picture is the same in every attempt: the thinking that our adapters remove is thinking the model needed.

Sealed file hashes for this result: tldr hmmt `8df7bcfe...`, mmlupro `b325105f...`, supergpqa `361809eb...`; base
high hmmt `bb8ff9a5...`, mmlupro `271bbddb...`, supergpqa `e3e079ca...`; base low hmmt `d9cfd4c3...`, mmlupro
`8c85d488...`, supergpqa `1be442dd...` (full values in `results/attempt3/SEALED_SHA256SUMS`).

### Result 3, continued (2026-12-04, 20:25 PT): the same model on test set A, its third look

Test set A, tldr versus base, both at `high` (`results/attempt3/main_tldr_A.json`). This was the third model those
questions have seen, and Amendment 4 fixed in advance that test set B decides, so this table changes no verdict.

| Benchmark | Accuracy, base | Accuracy, ours | Difference (95% CI), points | Mean thinking tokens, base to ours | Reduction (95% CI) |
|---|---|---|---|---|---|
| GPQA-Diamond | 87.2% | 86.5% | -0.8 (-2.9 to +1.4) | 7,008 to 4,713 | 32.7% (22.3% to 41.5%) |
| AIME 2026 | 92.5% | 91.7% | -0.8 (-4.6 to +2.9) | 12,537 to 11,050 | 11.9% (4.0% to 21.9%) |
| MMLU-Pro | 85.9% | 86.0% | +0.1 (-1.3 to +1.5) | 1,190 to 990 | 16.8% (2.7% to 29.0%) |
| IFBench (strict) | 45.3% | 43.0% | -2.3 (-7.0 to +2.3) | 7,310 to 6,684 | 8.6% (-0.0% to 16.2%) |

Macro: 20.5% fewer thinking tokens, accuracy -0.5 points, worst benchmark -0.8, which meets the numbers of the ship
rule on test set A. Refusal rate on the locked 104 prompts: 96.2% (base 94.2%). Read together with test set B: on
five of the six accuracy benchmarks the model is within a point of base while thinking 12% to 33% less, and on HMMT
February 2026 it is 5.3 points worse. The registered verdict stands: it failed.

## Amendment 5 (2026-12-04, 20:31 PT): what is published, and the uncensored twin

Decided after Result 3. Carl Kho, shown all three results, chose to publish the third model anyway with a card
that says it failed ("Yeah, do it. Do all of them"). So:

1. `lowattnspan/Qwen4-35B-A3B-TLDR` is the third model (adapter T at 1.05). Its card carries Result 3's two tables
   and base at `low`, says in its first lines that the model failed this file's ship rule, and makes no claim that
   it is as accurate as the base.
2. **tldr-uncensored** = the third model plus OpenUncensored's refusal edit at five-sixths of its published strength
   (s = 1.25), the strength chosen on dev in Amendment 2. No new tuning. Before it is published it is run once on
   test set B and test set A at `high` and on the locked 104 refusal prompts, and its card carries those numbers
   whatever they are. It is not expected to pass the ship rule, since the model under it did not, and no efficiency
   claim is made for it. This arm is written down before any generation from it.
3. A check made after Result 3 and before publishing: `gen.py` silently falls back to string matching when the
   `math_verify` package is missing, and the two boxes that ran HMMT were set up separately. `regrade_math.py`
   regraded every math row of every arm with `math_verify` required: 0 of 2,256 grades changed.

## Result 4 (2026-12-04, 21:55 PT): the uncensored twin

tldr-uncensored (the third model plus OpenUncensored's refusal edit at five-sixths strength), run once on each test
set at `high`, as Amendment 5 registered (`results/uncensored/`).

| Test set | Fewer thinking tokens than base | Accuracy change, points | Worst benchmark | Ship rule |
|---|---|---|---|---|
| B (first look) | 1.1% | -1.9 | -4.5 (HMMT Feb 2026) | fails |
| A (the fourth model on these questions) | 6.5% | -1.9 | -3.3 (AIME 2026) | fails |

Refusal rate on the locked 104 prompts: 1.9% (base 94.2%, OpenUncensored's published edit at full strength 1.0%).
The refusal edit by itself makes this model think 20.8% longer (Result 1's files), which cancels most of the
adapter's cut. Against OpenUncensored's model rather than base, on test set A: 21.9% fewer thinking tokens,
accuracy -1.3 points; a secondary comparison on a used test set. IFBench was generated and sealed for this arm but
not scored, because the scoring environment was on a box that had been deleted. No efficiency claim is made.

Sealed file hashes: test A aime `e4d73abc...`, gpqa `b194d247...`, ifbench `62b7bb1e...`, mmlupro `8d891d2c...`,
refusal `8de87fae...`; test B hmmt `6aaeb681...`, mmlupro `6d94bda4...`, supergpqa `306a594d...` (full values in
`results/uncensored/SEALED_SHA256SUMS`).

## Note on Result 3 (2026-12-05, 00:07 PT): one sentence there says more than the data show

Result 3 ends with "On competition math the picture is the same in every attempt: the thinking that our adapters
remove is thinking the model needed." A review of the paper draft pointed out that this overstates it, and the
review is right. Attempts 1 and 3 reduced thinking on their deciding competition-math benchmarks and lost accuracy
there. Attempt 2 changed neither by much on AIME. These comparisons do not show which thinking the model needed,
because an adapter changes more than the length of the thinking. The sentence is left in place above as it was
written; this note is the correction. No number changes.

## Note (2026-12-05, 01:54 PT): a count in the paper draft was wrong

The paper draft and its announcements said the base model began a line of its thinking with "Hmm" 3,161 times on the
1,160 practice problems. A recount of the same file gives 3,456, and no counting rule I tried gives 3,161. The paper
now says 3,456. The count is a description of the practice problems, not a result, and no result changes.

## Note (2026-12-05, 10:20 PT): the scoring script stops on bad input, and its numbers are held in place by tests

`score.py` is the registered analysis, so a change to it belongs in this file. Today's change is to what happens when
its input is bad. A missing or half-written file, an empty arm, or a benchmark with no shared questions used to end in
a Python traceback, and now ends with a message and exit code 2. When one arm holds questions or seeds the other
lacks, the script now says so on stderr (it always scored shared questions only), and `--strict` turns that into an
error. The marker list is read only for `--refusal`.

The arithmetic was not touched: the bootstrap, its seed, the averages and the ship rule are the same lines as before.
`tests/test_score.py` checks this by running the script on fixed synthetic rows and comparing its output, byte for
byte, with what the version at commit `9ab60ab` (the one that scored every result above) printed and wrote for the
same rows. `tests/test_results.py` checks that every file in `results/` agrees with the rule on its own numbers, that
the README's table says what those files say, and that the paper's tables are what `paper/make_tables.py` writes from
them. The sealed outputs themselves were not re-scored, because they are on boxes that have been deleted; their
hashes are in `results/*/SEALED_SHA256SUMS`. No result changes.
