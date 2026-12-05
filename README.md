# Can you teach Qwen4 to think less? A pre-registered attempt, and three failures

I tried to make `Qwen/Qwen4-35B-A3B` spend fewer thinking tokens at its default effort without losing accuracy. I
wrote the test, the settings and a pass rule in [`PREREG.md`](PREREG.md) before measuring anything, froze each model
with its hash before its test run, and tested three models. All three failed the rule. The base model's own
`reasoning_effort="low"` setting did as well or better.

The pass rule: at least 10% fewer thinking tokens on average over three benchmarks, at most 1.5 points of accuracy
lost on average, and no benchmark down more than 3 points, against the base model at `high`.

| Model | Test set | Fewer thinking tokens | Accuracy change, points | Worst benchmark | Rule |
|---|---|---|---|---|---|
| 1. Adapter trained on the model's shortest correct answers | A (first look) | 34.7% | -3.4 | -5.0 | fails |
| 2. "Tail-trim" adapter: only runaway answers are cut | A (second look) | 8.1% | -0.0 | -0.5 | fails |
| 3. The tail-trim adapter at 1.05x strength | B (fresh, first look) | 15.9% | -2.0 | -5.3 | fails |
| 3. Same model | A (third look, not deciding) | 20.5% | -0.5 | -0.8 | meets the numbers |
| Base model, `low` instead of `high` | A | 21.6% | -1.1 | -1.3 | meets the numbers |
| Base model, `low` instead of `high` | B | 22.5% | -1.3 | -1.9 | meets the numbers |

Test set A is GPQA-Diamond, AIME 2026 and a 1,000-question slice of MMLU-Pro. Test set B, registered after A had been
used twice, is 500 hard SuperGPQA questions, HMMT February 2026 and a second MMLU-Pro slice. Every table with its
intervals is in `PREREG.md` and the files are in `results/`.

The third model is published anyway, with a card that says it failed:
[lowattnspan/Qwen4-35B-A3B-TLDR](https://huggingface.co/lowattnspan/Qwen4-35B-A3B-TLDR) and its uncensored twin
[lowattnspan/Qwen4-35B-A3B-TLDR-Uncensored](https://huggingface.co/lowattnspan/Qwen4-35B-A3B-TLDR-Uncensored), each
with a `-GGUF` repo.

## What I learned

- **A few runaway answers hold most of the thinking.** In the training pool, the 13% of answers that ran past 4,000
  thinking tokens held 80% of all thinking tokens. Shortening every answer a little attacks the wrong place.
- **Removing the "second-guessing" direction from the weights made the model think longer.** The training-free
  edit (`capture.py`, `direction.py`, `edit_ext.py`) lengthened thinking 40 to 70% on practice problems.
- **Practice problems flattered the first model.** They predicted +0.6 points; the locked test said -3.4.
- **Adapter strength has a cliff.** On practice problems the tail-trim adapter went from a 9.5% cut at 1.0x to 77%
  (and 15 points of accuracy lost) at 1.5x.
- **Compare against the effort setting.** A "thinks less" model should be shown beside the base model at lower
  effort on the same questions. Here that plain setting was the one to beat, and none of the three beat it.

## Files

| File | What it does |
|---|---|
| `PREREG.md` | The pre-registration, its amendments and four results, in the order they happened |
| `paper/main.pdf` | An eight-page write-up of the whole thing (a draft, not yet on arXiv); `paper/build.sh` rebuilds it from the result files |
| `data_prep.py`, `data_prep_b.py` | Build test sets A and B and the practice sets, with SHA-256 hashes in `data/` |
| `gen.py` | Runs a model with vLLM; records thinking tokens (ids before `</think>`), correctness and text |
| `score.py`, `score_ifbench.py`, `regrade_math.py` | The registered analysis: paired bootstrap per benchmark, averages, the pass rule |
| `make_train_pool.py`, `select_shortest.py` | Model 1: the model's own answers, the shortest correct one per problem |
| `tail_trim.py`, `combine_tail.py` | Models 2 and 3: cut only the runaway answers, at the earliest point where three forced answers are all correct |
| `sft.py`, `merge_lora.py` | Train the LoRA and fold it into the weights, with every rewritten tensor verified |
| `capture.py`, `direction.py`, `edit_ext.py`, `sweep.py` | The weight-edit experiments and the practice-set sweeps |
| `sealed_test.sh`, `sealed_testb.sh` | Run one model on a locked test set |
| `build_tldr.sh`, `release_build.sh`, `gguf_prep.sh`, `make_card.py`, `upload_tldr.py` | Build and publish the release files and cards |
| `results/` | Scored comparisons and the hashes of every sealed output file |

Everything ran on vLLM's `vllm/vllm-openai:qwen4` image on one GPU per run.

## Credits

Qwen (base model, Apache-2.0). OpenUncensored (the refusal edit used in the uncensored twin, Apache-2.0). The idea of
a model trained to think less comes from UkisAI's Swift and BottleCap AI's ThinkingCap. This is not a Swift model, it
uses no UkisAI weights or data, and it is not affiliated with UkisAI.
