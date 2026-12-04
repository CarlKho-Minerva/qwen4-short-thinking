#!/usr/bin/env bash
# chain_calib.sh - on the box finishing the sealed uncensored arm: when it is sealed, stop the queue (base low is
# already running elsewhere) and calibrate the harder dev subset on models whose locked-test result is known.
while ! grep -q "SEALED ou high" /root/w/sealed2.log; do sleep 10; done
pkill -f sealed_test.sh; pkill -f gen.py; pkill -f EngineCore; sleep 8
for p in $(nvidia-smi --query-compute-apps=pid --format=csv,noheader); do kill -9 "$p" 2>/dev/null; done
sleep 3
cd /root/w && mkdir -p adapters && cp -r /results/sft_B adapters/
PYTHONPATH=/root/w python3 sweep.py --model /root/models/q4base --dev v2 --dirs out/directions_high.pt   --ou ou/edit.safetensors --configs calib.json --outdir out/calib
echo CALIB_DONE
