# Short-thinking, uncensored Qwen4-35B-A3B: the recipe

Qwen4 opens a thinking step with "Hmm" about three times per problem. This repo finds the direction its activations
take right before it second-guesses itself, removes that direction from the weights (no training), and stacks it
with OpenUncensored's refusal edit. Everything here was pre-registered: the test set, settings and ship rule are in
`PREREG.md`, written before any measurement, and every tuning run is labelled exploratory.

| File | What it does |
|---|---|
| `PREREG.md` | The locked test (GPQA-Diamond, AIME 2026, MMLU-Pro slice, IFBench, refusals) and the ship rule |
| `data_prep.py` | Builds the test and dev sets as JSONL with SHA-256 hashes (`data/SHA256SUMS`) |
| `gen.py` | Runs the model with vLLM; records thinking tokens (ids before `</think>`), correctness, text |
| `capture.py` | Records the stream sum of Qwen4's four hyper-connection streams after every layer, at the blank line before each thinking step, labelled re-check or ordinary |
| `direction.py` | Mean difference per layer, shared mean direction projected out, made orthogonal to the refusal basis; held-out AUC per layer |
| `edit_ext.py` | vLLM worker extension: swaps rank-k residual-writer edits into a running model through vLLM's own weight reload, and the capture hooks |
| `sweep.py` | Proves the reload path is exact, then tries edit settings on the dev set |
| `build_release.py` | Writes the full edited checkpoint and verifies every tensor |
| `make_train_pool.py`, `select_shortest.py`, `sft.py`, `merge_lora.py` | Release 2: sample the model's own answers, keep the shortest correct one per problem, train a LoRA on them, fold it into the weights |
| `score.py` | The pre-registered analysis: paired bootstrap per benchmark, macro averages, ship rule |
| `uncensor_swift.sh` | Applies the refusal edit to another Qwen4 derivative and measures it |

The edit, for every residual writer W in the chosen layer band (`linear_attn.out_proj`, `self_attn.o_proj`,
`mlp.shared_expert.down_proj`, fused `mlp.experts.down_proj`), on the 2048-wide hidden axis:

    W' = W - s * r r^T W

Credits: Qwen (base model, Apache-2.0); OpenUncensored (refusal edit, Apache-2.0); the ideas of UkisAI's Swift,
SEAL and Reflection Steering. Not affiliated with UkisAI, and no Swift weights are used.
