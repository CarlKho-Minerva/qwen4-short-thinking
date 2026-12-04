#!/usr/bin/env bash
# uncensor_swift.sh - the second front (2026-12-04): if UkisAI ships a Swift of Qwen4 first, be first with an
# uncensored copy. Runs ON a GPU box (dt.py up ...), with the code from this folder in /root/w.
#
#   uncensor_swift.sh <ukisai/repo-id> <out_dir>
#
# 1. downloads their weights, 2. applies OpenUncensored's published rank-2 refusal edit with build_release.py
# (which verifies every edited tensor and that every other shard is byte-identical), 3. measures refusals on the
# 104 held-out harmful prompts and a quick practice-set accuracy check, base Swift versus ours. It does NOT upload:
# publishing needs their LICENSE and NOTICE kept (Swift Open License v1.0 allows derivatives under $1M revenue) and a
# model card with only measured numbers, which the thread writes from out_dir/report.txt.
set -euo pipefail
SRC_REPO="$1"; OUT="$2"
cd /root/w
export HF_HUB_ENABLE_HF_TRANSFER=1 HF_XET_HIGH_PERFORMANCE=1
hf download "$SRC_REPO" --local-dir /root/models/swift --max-workers 16
test -f /root/models/swift/LICENSE || { echo "FAIL: no LICENSE in $SRC_REPO; stop and read their terms first"; exit 1; }
python3 - <<'PY'
import torch
from safetensors.torch import load_file
ou = load_file("ou/edit.safetensors")
comp = {"name": "openuncensored", "per_tensor": {k[:-2]: (ou[k], float(ou[k[:-2] + ".s"][0])) for k in ou if k.endswith(".B")}}
torch.save({"components": [comp], "note": "OpenUncensored refusal edit applied to UkisAI Swift weights"}, "spec_ou_swift.pt")
print("spec written:", len(comp["per_tensor"]), "tensors")
PY
python3 build_release.py /root/models/swift spec_ou_swift.pt "$OUT"
for M in /root/models/swift "$OUT"; do
  tag=$(basename "$M")
  python3 gen.py --model "$M" --data data/test_refusal_harmful.jsonl --effort off --max-tokens 1024 \
    --out "out/front2_refusal_${tag}.jsonl" --tag front2
  python3 gen.py --model "$M" --data data/dev_aime2425.jsonl,data/dev_mmlupro600.jsonl --limit 200 --effort high \
    --max-tokens 65536 --out "out/front2_dev_${tag}.jsonl" --tag front2-exploratory
done
{ for M in swift "$(basename "$OUT")"; do
    echo "== $M"; python3 score.py --refusal "out/front2_refusal_${M}.jsonl"; done
  python3 score.py --base out/front2_dev_swift.jsonl --ours "out/front2_dev_$(basename "$OUT").jsonl"; } | tee "$OUT/report.txt"
