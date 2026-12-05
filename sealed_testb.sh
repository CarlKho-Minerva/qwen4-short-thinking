#!/usr/bin/env bash
# sealed_testb.sh - run one arm on locked test set B (PREREG.md amendment 4). usage: MODEL=dir sealed_testb.sh <arm> <effort> [--edit spec.pt]
set -euo pipefail
ARM=$1; E=$2; shift 2; EXTRA="$*"
cd /root/w && mkdir -p sealed /results/sealed
MODEL=${MODEL:-/root/models/q4base}
run() { python3 gen.py --model "$MODEL" $EXTRA --effort "$E" --tag "testb-$ARM" "$@"; }
run --data data/testb_supergpqa500.jsonl --seeds 2 --max-tokens 81920 --out "sealed/testb_${ARM}_${E}_supergpqa.jsonl"
run --data data/testb_hmmt2026.jsonl --seeds 8 --max-tokens 81920 --out "sealed/testb_${ARM}_${E}_hmmt.jsonl"
run --data data/testb_mmlupro1000.jsonl --seeds 1 --max-tokens 32768 --out "sealed/testb_${ARM}_${E}_mmlupro.jsonl"
cp sealed/testb_${ARM}_${E}_*.jsonl /results/sealed/
sha256sum sealed/testb_${ARM}_${E}_*.jsonl
echo "SEALED-B $ARM $E"
