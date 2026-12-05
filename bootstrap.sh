#!/usr/bin/env bash
# bootstrap.sh - a fresh Daytona box to a working copy: code and data from the volume, base weights, the refusal edit,
# the math checker (gen.py must never fall back to string matching), GGUF tools. usage: bootstrap.sh
set -euo pipefail
mkdir -p /root/w /root/models && cd /root/w
tar xzf /results/w_snapshot.tgz
cp /results/testb/testb_*.jsonl /results/testb/SHA256SUMS_testb data/ && cp /results/testb/sealed_testb.sh . && chmod +x *.sh
(cd data && sha256sum -c SHA256SUMS >/dev/null && sha256sum -c SHA256SUMS_testb >/dev/null) && echo DATA_OK
pip install -q math-verify 2>&1 | grep -v WARNING | tail -1 || true
python3 -c 'import math_verify; print("math_verify ok")'
mkdir -p adapters/sft_T && cp -r /results/sft_T/final adapters/sft_T/
echo "c24f30cb7db23d71c950ab213f5aa5938ff5a758d8b91b753713bb181c88a8b1  adapters/sft_T/final/adapter_model.safetensors" | sha256sum -c
export HF_XET_HIGH_PERFORMANCE=1
hf download Qwen/Qwen4-35B-A3B --revision 849378c8db0d4537b7c6731738147378729d8920 --local-dir /root/models/q4base --max-workers 16 >/dev/null
test -f ou/edit.safetensors || hf download OpenUncensored/Qwen4-35B-A3B-Uncensored edit.safetensors --local-dir ou >/dev/null
ls -la ou/edit.safetensors; du -sh /root/models/q4base
echo BOOTSTRAP_DONE
