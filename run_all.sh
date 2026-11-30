#!/usr/bin/env bash
# Reproduce every table and every number in
# "When Disclosure Dates and Prices Diverge: Evidence from the Funeral Rule" (T. J. Canann),
# revised version (November 2026).
# Usage: bash run_all.sh   (Python steps always run; PDFs and number checks need LaTeX and pdftotext)
set -euo pipefail
cd "$(dirname "$0")"
PY=${PYTHON:-python3}
ROOT="$PWD"
export AUSTIN_PIPELINE="$ROOT/austin_pipeline" KC_DIR="$ROOT/kansas_city"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLBACKEND=Agg
mkdir -p logs letter/output letter/rr_output letter/manuscript/tables
run() { local log="$1"; shift; "$@" > "$ROOT/logs/$log.log" 2>&1 || { echo "FAILED: $* (see logs/$log.log)"; exit 1; }; }

echo "[1/5] Austin pipeline: audited panel, corrections, base outputs"
cd "$AUSTIN_PIPELINE"
for s in apply_source_corrections.py replicate_CEP_phase3d.py revision_analysis.py adversarial_analysis.py; do
  echo "  $s"; run "$s" "$PY" "$s"
done

echo "[2/5] Base analysis: 2x2 table, list age, bootstrap, simulation, diagnostics"
cd "$ROOT/letter"
run el_analysis        "$PY" el_analysis.py "$AUSTIN_PIPELINE"
run sim_and_bootstrap  "$PY" sim_and_bootstrap.py
run el_appendix        "$PY" el_appendix.py
run build_el_tables    "$PY" build_el_tables.py     # tables of the submitted version (used by the tracked-changes build)

echo "[3/5] Revision analysis: each price, casket-list dates, ownership, attrition, Kansas City intervals, simulations"
run parse_cpl_dates    "$PY" rr/parse_cpl_dates.py "$AUSTIN_PIPELINE" rr_output   # needs pdftotext (poppler)
run rr_analysis        "$PY" rr/rr_analysis.py
run rr_analysis2       "$PY" rr/rr_analysis2.py
run build_rr_tables    "$PY" rr/build_rr_tables.py
run build_rr_appendix  "$PY" rr/build_rr_appendix.py

echo "[4/5] Manuscripts (if LaTeX is available)"
if command -v latexmk >/dev/null 2>&1 && command -v pdftotext >/dev/null 2>&1; then
  (cd manuscript && for t in manuscript anon ssrn appendix; do latexmk -C "$t.tex" >/dev/null 2>&1 || true; done)
  PYTHON="$PY" bash rr/build_ms.sh > "$ROOT/logs/build_ms.log" 2>&1 || { echo "LaTeX failed: manuscript"; exit 1; }
  (cd manuscript && for t in anon ssrn appendix; do
     latexmk -pdf -interaction=nonstopmode "$t.tex" > "$ROOT/logs/latex_$t.log" 2>&1 || { echo "LaTeX failed: $t"; exit 1; }
   done)
  if command -v latexdiff >/dev/null 2>&1; then
    bash rr/build_trackchanges.sh > "$ROOT/logs/trackchanges.log" 2>&1 || echo "  tracked-changes build failed (see logs/trackchanges.log)"
  else
    echo "  latexdiff not found: skipping the tracked-changes version"
  fi
  echo "[5/5] Number checks"
  "$PY" rr/check_rr_numbers.py manuscript/manuscript.pdf > "$ROOT/logs/check_numbers.log" 2>&1 || { tail -5 "$ROOT/logs/check_numbers.log"; echo "NUMBER CHECKS FAILED"; exit 1; }
  tail -1 "$ROOT/logs/check_numbers.log"
  cat manuscript/wordcount_line.tex
else
  echo "  latexmk or pdftotext not found: skipping PDFs and number checks (tables are in letter/manuscript/tables)"
fi
echo "Done."
