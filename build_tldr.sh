#!/usr/bin/env bash
# build_tldr.sh - release files for the third model (PREREG amendment 5). usage: build_tldr.sh plain|uncensored <gguf bin asset>
set -euo pipefail
KIND=$1; ASSET=$2
cd /root/w
while ! grep -q BOOTSTRAP_DONE /root/bootstrap.log; do sleep 15; done
rm -rf /root/models/release
if [ "$KIND" = uncensored ]; then
  NAME=Qwen4-35B-A3B-TLDR-Uncensored
  python3 - <<'PY'
import torch
from safetensors.torch import load_file
ou = load_file("ou/edit.safetensors")
k = 5.0 / 6.0
comp = {"name": "openuncensored-x5/6", "per_tensor": {n[:-2]: (ou[n], float(ou[n[:-2] + ".s"][0]) * k) for n in ou if n.endswith(".B")}}
print("refusal edit:", len(comp["per_tensor"]), "tensors, strengths", sorted({round(s, 4) for _, s in comp["per_tensor"].values()}))
torch.save({"components": [comp]}, "spec_ou56.pt")
PY
  python3 merge_lora.py /root/models/q4base adapters/sft_T/final /root/models/release --scale 1.05 --spec spec_ou56.pt
else
  NAME=Qwen4-35B-A3B-TLDR
  python3 merge_lora.py /root/models/q4base adapters/sft_T/final /root/models/release --scale 1.05
fi
echo "MERGED $NAME"
bash gguf_prep.sh "$ASSET"
./release_build.sh gguf "$NAME"
echo "GGUF_DONE $NAME"
