#!/usr/bin/env bash
# run_sft.sh - one release-2 variant end to end on a box (exploratory until frozen): select the shortest correct
# answers, train the LoRA, fold it into full weights, run the dev subset. usage: run_sft.sh <tag> <rank> <lr> <epochs>
set -euo pipefail
TAG=$1; RANK=$2; LR=$3; EPOCHS=$4
cd /root/w
for p in $(nvidia-smi --query-compute-apps=pid --format=csv,noheader); do kill -9 "$p" 2>/dev/null || true; done
mkdir -p out/samples && cp -n /results/train_high_s01.jsonl /results/train_low_s01.jsonl /results/train_low_s2.jsonl /results/train_low_s4.jsonl out/samples/
SEL=${SEL:-out/sft_sel.jsonl}   # SEL=out/sft_sel_ee.jsonl trains on the early-exit version (early_exit.py)
if [ "$SEL" = out/sft_sel.jsonl ]; then
  python3 select_shortest.py out/sft_sel.jsonl out/samples/train_high_s01.jsonl out/samples/train_low_s01.jsonl out/samples/train_low_s2.jsonl out/samples/train_low_s4.jsonl
fi
sha256sum "$SEL"
/root/tvenv/bin/python sft.py --model /root/models/q4base --pool data/train_pool.jsonl --sel "$SEL" \
  --out "out/sft_$TAG" --rank "$RANK" --lr "$LR" --epochs "$EPOCHS" --accum 8 --max-len "${MAXLEN:-8192}"
mkdir -p "/results/sft_$TAG" && cp -r "out/sft_$TAG/final" "/results/sft_$TAG/" && cp "out/sft_$TAG/train_log.jsonl" "/results/sft_$TAG/"
/root/tvenv/bin/python merge_lora.py /root/models/q4base "out/sft_$TAG/final" "/root/models/q4sft_$TAG"
PYTHONPATH=/root/w python3 sweep.py --model "/root/models/q4sft_$TAG" --dirs out/directions_high.pt --ou ou/edit.safetensors \
  --configs "${EVALCFG:-sft_eval.json}" --dev "${DEVSET:-v1}" --outdir "out/eval_sft_$TAG"
cp "out/eval_sft_$TAG/summary.jsonl" "/results/sft_$TAG/dev_summary.jsonl"
echo "RUNSFT_DONE $TAG"
