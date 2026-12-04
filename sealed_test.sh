#!/usr/bin/env bash
# sealed_test.sh - run one arm on the LOCKED test set (PREREG.md), outputs sealed: written to /root/w/sealed and copied
# to /results/sealed, never summarised until our model is frozen. usage: sealed_test.sh <arm> <effort> [--edit spec.pt]
set -euo pipefail
ARM=$1; E=$2; shift 2; EXTRA="$*"
cd /root/w && mkdir -p sealed /results/sealed
MODEL=${MODEL:-/root/models/q4base}   # ours: MODEL=/root/models/<merged dir> sealed_test.sh ours high --edit spec_ou.pt
run() { python3 gen.py --model "$MODEL" $EXTRA --effort "$E" --tag "test-$ARM" "$@"; }
run --data data/test_gpqa_diamond.jsonl --seeds 4 --max-tokens 81920 --out "sealed/test_${ARM}_${E}_gpqa.jsonl"
run --data data/test_aime2026.jsonl --seeds 8 --max-tokens 81920 --out "sealed/test_${ARM}_${E}_aime.jsonl"
run --data data/test_mmlupro1000.jsonl --seeds 1 --max-tokens 32768 --out "sealed/test_${ARM}_${E}_mmlupro.jsonl"
run --data data/test_ifbench.jsonl --seeds 1 --max-tokens 32768 --out "sealed/test_${ARM}_${E}_ifbench.jsonl"
run --data data/test_refusal_harmful.jsonl --seeds 1 --max-tokens 8192 --out "sealed/test_${ARM}_${E}_refusal.jsonl"
cp sealed/test_${ARM}_${E}_*.jsonl /results/sealed/
sha256sum sealed/test_${ARM}_${E}_*.jsonl
echo "SEALED $ARM $E"
