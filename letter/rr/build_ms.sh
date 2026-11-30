#!/usr/bin/env bash
# Build the revised manuscript twice so the title-page word count reflects the final text.
set -e
cd "$(dirname "$0")/.."
PY=${PYTHON:-python3}
"$PY" rr/build_rr_tables.py >/dev/null
(cd manuscript && latexmk -pdf -interaction=nonstopmode manuscript.tex >/dev/null 2>&1)
"$PY" rr/wordcount_rr.py manuscript/manuscript.pdf >/dev/null
(cd manuscript && latexmk -g -pdf -interaction=nonstopmode manuscript.tex >/dev/null 2>&1)
"$PY" rr/check_rr_numbers.py manuscript/manuscript.pdf | tail -1
cat manuscript/wordcount_line.tex
