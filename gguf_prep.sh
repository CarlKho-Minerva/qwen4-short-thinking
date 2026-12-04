#!/usr/bin/env bash
# gguf_prep.sh - llama.cpp tools for the GGUF release, on a GPU box (2026-12-04). Official release b12992: the source
# archive for convert_hf_to_gguf.py and gguf-py, and the prebuilt Linux x64 binaries for llama-quantize / llama-server.
set -euo pipefail
mkdir -p /root/gguf && cd /root/gguf
curl -sL -o src.tar.gz https://github.com/ggml-org/llama.cpp/archive/refs/tags/b12992.tar.gz
tar xzf src.tar.gz && mv llama.cpp-b12992 src
curl -sL -o bin.tar.gz "https://github.com/ggml-org/llama.cpp/releases/download/b12992/$1"
mkdir -p bin && tar xzf bin.tar.gz -C bin --strip-components=1
python3 -m venv --system-site-packages /root/gguf/venv
/root/gguf/venv/bin/pip install -q -e src/gguf-py sentencepiece protobuf 2>&1 | grep -v notice | tail -2 || true
ls bin | grep -E "quantize|server" | head; find bin -name "llama-quantize*" | head -2
/root/gguf/venv/bin/python src/convert_hf_to_gguf.py --help 2>&1 | grep -E "mtp|mmproj|outtype" | head -6
echo GGUFPREP_DONE
