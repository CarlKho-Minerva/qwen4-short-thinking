#!/usr/bin/env bash
# release_build.sh - from a frozen adapter to release files, on a GPU box (2026-12-04).
#   release_build.sh weights <adapter_dir>     base + LoRA + OpenUncensored edit -> /root/models/release (verified)
#   release_build.sh gguf <name>               BF16 GGUF, Q4_K_M and Q8_0 quants, MTP draft head, mmproj
# The locked test is run separately with:  MODEL=/root/models/release ./sealed_test.sh ours <effort>
set -euo pipefail
cd /root/w
case "$1" in
weights)
  test -f spec_ou.pt || python3 - <<'PY'
import torch
from safetensors.torch import load_file
ou = load_file("ou/edit.safetensors")
comp = {"name": "openuncensored", "per_tensor": {k[:-2]: (ou[k], float(ou[k[:-2] + ".s"][0])) for k in ou if k.endswith(".B")}}
torch.save({"components": [comp]}, "spec_ou.pt")
PY
  rm -rf /root/models/release
  /root/tvenv/bin/python merge_lora.py /root/models/q4base "$2" /root/models/release --spec spec_ou.pt
  cat /root/models/release/MERGE_SUMMARY.json
  ;;
gguf)
  NAME=$2; G=/root/gguf; OUT=/root/models/gguf; mkdir -p "$OUT"
  PY=$G/venv/bin/python
  $PY $G/src/convert_hf_to_gguf.py /root/models/release --outtype bf16 --outfile "$OUT/$NAME-BF16.gguf"
  $PY $G/src/convert_hf_to_gguf.py /root/models/release --mtp --outtype q8_0 --outfile "$OUT/mtp-$NAME-Q8_0.gguf"
  $PY $G/src/convert_hf_to_gguf.py /root/models/release --mmproj --outtype bf16 --outfile "$OUT/mmproj-$NAME-BF16.gguf"
  export LD_LIBRARY_PATH=$G/bin:${LD_LIBRARY_PATH:-}
  $G/bin/llama-quantize "$OUT/$NAME-BF16.gguf" "$OUT/$NAME-Q4_K_M.gguf" Q4_K_M
  $G/bin/llama-quantize "$OUT/$NAME-BF16.gguf" "$OUT/$NAME-Q8_0.gguf" Q8_0
  ls -la "$OUT"; sha256sum "$OUT"/*.gguf | tee "$OUT/SHA256SUMS"
  ;;
*) echo "usage: release_build.sh weights <adapter_dir> | gguf <name>"; exit 2 ;;
esac
