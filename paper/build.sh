#!/bin/sh
# Rebuild the paper from the result files. Run from anywhere:  sh paper/build.sh
# 1. numbers and tables from results/*.json and prereg_numbers.json, 2. the figure, 3. the PDF.
# Uses pdflatex + bibtex when they are on PATH (what arXiv runs), otherwise tectonic. Fails loudly when neither exists.
set -e
cd "$(dirname "$0")"
python make_tables.py
python make_fig.py
if command -v pdflatex >/dev/null 2>&1; then
  pdflatex -interaction=nonstopmode -halt-on-error main.tex >/dev/null
  bibtex main >/dev/null
  pdflatex -interaction=nonstopmode -halt-on-error main.tex >/dev/null
  pdflatex -interaction=nonstopmode -halt-on-error main.tex >/dev/null
elif command -v tectonic >/dev/null 2>&1; then
  tectonic --keep-logs --keep-intermediates main.tex >/dev/null
else
  echo "FAIL: neither pdflatex nor tectonic is on PATH; main.pdf was not rebuilt" >&2
  exit 1
fi
if grep -E "undefined|Overfull" main.log; then echo "FAIL: see main.log" >&2; exit 1; fi
echo "built main.pdf"
