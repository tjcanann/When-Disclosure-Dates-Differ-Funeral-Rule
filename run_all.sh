#!/usr/bin/env bash
# Replication package for "When Disclosure Dates and Prices Diverge: Evidence from the Funeral Rule"
# (Taylor Canann, Applied Economics Letters, https://doi.org/10.1080/13504851.2026.2782094).
# Reproduces every table (Tables 1-2 and online appendix Tables A1-A15) and checks every number in
# the article against the computed value.
# Usage: bash run_all.sh   (needs Python and pdftotext from poppler)
set -euo pipefail
cd "$(dirname "$0")"
PY=${PYTHON:-python3}
ROOT="$PWD"
export AUSTIN_PIPELINE="$ROOT/austin_pipeline" KC_DIR="$ROOT/kansas_city"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLBACKEND=Agg
mkdir -p logs letter/output letter/rr_output letter/tables
run() { local log="$1"; shift; "$@" > "$ROOT/logs/$log.log" 2>&1 || { echo "FAILED: $* (see logs/$log.log)"; exit 1; }; }

echo "[1/4] Austin pipeline: audited panel, corrections, base outputs"
cd "$AUSTIN_PIPELINE"
for s in apply_source_corrections.py replicate_CEP_phase3d.py revision_analysis.py adversarial_analysis.py; do
  echo "  $s"; run "$s" "$PY" "$s"
done

echo "[2/4] Base analysis: 2x2 table, list age, bootstrap, simulation, diagnostics"
cd "$ROOT/letter"
run el_analysis        "$PY" el_analysis.py "$AUSTIN_PIPELINE"
run sim_and_bootstrap  "$PY" sim_and_bootstrap.py
run el_appendix        "$PY" el_appendix.py

echo "[3/4] Each price, casket-list dates, ownership, attrition, Kansas City intervals, simulations; tables"
run parse_cpl_dates    "$PY" rr/parse_cpl_dates.py "$AUSTIN_PIPELINE" rr_output   # needs pdftotext (poppler)
run rr_analysis        "$PY" rr/rr_analysis.py
run rr_analysis2       "$PY" rr/rr_analysis2.py
run build_rr_tables    "$PY" rr/build_rr_tables.py
run build_rr_appendix  "$PY" rr/build_rr_appendix.py

echo "[4/4] Number checks against the published article"
"$PY" rr/check_rr_numbers.py > "$ROOT/logs/check_numbers.log" 2>&1 || { tail -5 "$ROOT/logs/check_numbers.log"; echo "NUMBER CHECKS FAILED"; exit 1; }
tail -1 "$ROOT/logs/check_numbers.log"
echo "Done. Tables are in letter/tables; the number checks are in letter/rr_output/key_numbers.csv."
