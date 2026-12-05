# I tried to teach Qwen4 to think less. All three models failed.

Before I measured anything, I wrote down the test, the settings and what would count as a win in [`PREREG.md`](PREREG.md). I wanted `Qwen/Qwen4-35B-A3B` to spend fewer thinking tokens at its default effort without losing accuracy.

To pass, a model had to use at least 10% fewer thinking tokens on average over three benchmarks, lose at most 1.5 points of accuracy on average, and have no benchmark down more than 3 points, against the base model at `high`.

I froze each model with its hash before testing it. Did any of the three pass? No. The base model's own `reasoning_effort="low"` setting did as well or better.

| Model | Test set | Fewer thinking tokens | Accuracy change, points | Worst benchmark | Rule |
|---|---|---|---|---|---|
| 1. Adapter trained on the model's shortest correct answers | A (first look) | 34.7% | -3.4 | -5.0 | fails |
| 2. "Tail-trim" adapter: only runaway answers are cut | A (second look) | 8.1% | -0.0 | -0.5 | fails |
| 3. The tail-trim adapter at 1.05x strength | B (fresh, first look) | 15.9% | -2.0 | -5.3 | fails |
| 3. Same model | A (third look, not deciding) | 20.5% | -0.5 | -0.8 | meets the numbers |
| Base model, `low` instead of `high` | A | 21.6% | -1.1 | -1.3 | meets the numbers |
| Base model, `low` instead of `high` | B | 22.5% | -1.3 | -1.9 | meets the numbers |

Test set A contains GPQA-Diamond, AIME 2026 and a 1,000-question slice of MMLU-Pro. By the time I'd used A twice, I needed a fresh test. I registered test set B: 500 hard SuperGPQA questions, HMMT February 2026 and a second MMLU-Pro slice. The tables and their intervals are all in `PREREG.md`. The result files are in `results/`.

I published the third model anyway. Its model card says it failed:
[lowattnspan/Qwen4-35B-A3B-TLDR](https://huggingface.co/lowattnspan/Qwen4-35B-A3B-TLDR) and its uncensored twin
[lowattnspan/Qwen4-35B-A3B-TLDR-Uncensored](https://huggingface.co/lowattnspan/Qwen4-35B-A3B-TLDR-Uncensored), each
with a `-GGUF` repo.

## What I learned

In the training pool, the 13% of answers that ran past 4,000 thinking tokens accounted for 80% of all thinking tokens. I think trying to make every answer a little shorter is the wrong way to go about this. Most of the thinking happens in relatively few answers.

I tried removing the "second-guessing" direction from the weights, figuring the model would spend less time second-guessing itself. The training-free edit (`capture.py`, `direction.py`, `edit_ext.py`) made it think 40 to 70% longer on practice problems.

The first model looked good on practice problems. They predicted +0.6 points. The locked test said -3.4.

Turning up the adapter strength was weird. On practice problems, the tail-trim adapter cut thinking by 9.5% at 1.0x and 77% at 1.5x. Of course, by then it had also lost 15 points of accuracy.

There's a comparison I think anyone training a model to think less should make: run the base model at lower effort on the same questions. That's what I needed to beat here. None of the three did.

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
| `tests/` | Checks for the scorer, the graders and the published numbers; no GPU needed |

Everything ran on vLLM's `vllm/vllm-openai:qwen4` image on one GPU per run.

## Check my numbers

You don't need a GPU for this part, only Python 3.12:

```
python -m unittest discover -s tests
```

That runs 44 checks in about half a minute. They hold the scoring script to the outputs of the version that scored the study, try the pass rule on each side of each of its three lines, and confirm that the table above and the paper's tables are what the files in `results/` say. The same checks run on every push.

The code is under the Apache-2.0 license, the same as the base model.

## Credits

The base model is from Qwen (Apache-2.0). The refusal edit in the uncensored twin is from OpenUncensored (Apache-2.0). I got the idea of training a model to think less from UkisAI's Swift and BottleCap AI's ThinkingCap.

This is not a Swift model, it uses no UkisAI weights or data, and it is not affiliated with UkisAI.
