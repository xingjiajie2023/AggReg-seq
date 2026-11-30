#!/usr/bin/env bash
# Full reproduction of the C3 parameter sensitivity + six case studies.
# Nothing here retrains, resamples or writes back into the main C3 table.
set -euo pipefail
cd "$(dirname "$0")/.."

PY=${AGGREG_PYTHON:-${PY:-$(command -v python)}}
OUT=outputs/param_case_v1

echo "== 1. parameter scan (21 unique configs x 24 pairs) =="
$PY -u run_parameter_sensitivity.py --config configs/param_case_v1.yaml \
    --datasets dev,embryo2 --out "$OUT"

echo "== 2. scoring, tables, sensitivity figures =="
$PY -u eval_parameter_sensitivity.py --config configs/param_case_v1.yaml \
    --out "$OUT"

echo "== 3. fixed-rule case selection =="
$PY -u select_case_studies.py --config configs/param_case_v1.yaml --out "$OUT"

echo "== 4. case figures =="
$PY -u plot_case_studies.py --config configs/param_case_v1.yaml --out "$OUT"

echo "== done: $OUT =="
