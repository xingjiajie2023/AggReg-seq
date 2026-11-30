#!/usr/bin/env bash
# Frozen A0+P3+B2 nTRE G0-G3 driver. Inference only; no retraining.
# Usage:
#   bash scripts/run_ntre_geometry.sh                 # interface check (2 pairs)
#   bash scripts/run_ntre_geometry.sh full           # all 12 pairs, all groups
#   bash scripts/run_ntre_geometry.sh score          # unified scoring + plots
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${AGGREG_PYTHON:-${PY:-$(command -v python)}}
OUT="${OUT:-outputs/ntre_geometry}"
MODE="${1:-check}"

if [ "$MODE" = "check" ]; then
  PAIRS="shift_n256_f8-16_k1_p0012,shift_n1024_f4-8_k0_p0001"
  GROUPS="I0,G0,G1,G2,G3,R1"
  SCOUT="${OUT}/_interface_check"
  $PY -u run_ntre_geometry.py --out "$SCOUT" --groups "$GROUPS" \
      --pairs "$PAIRS" --no-skip 2>&1 | tee "${OUT}_interface_check.log"
elif [ "$MODE" = "full" ]; then
  GROUPS="I0,G0,G1,G2,G3,R1"
  $PY -u run_ntre_geometry.py --out "$OUT" --groups "$GROUPS" \
      --pairs all 2>&1 | tee "${OUT}_full.log"
elif [ "$MODE" = "score" ]; then
  $PY -u eval_ntre_geometry.py --out "$OUT" 2>&1 | tee "${OUT}_eval.log"
elif [ "$MODE" = "anchor" ]; then
  # Limited engineering check (prompt 6.5): one setting chosen by dev-set mean.
  for LAM in 0.01 0.1 1.0; do
    TAG="${OUT}/anchor_grid/lam${LAM}"
    echo "=== lambda_anchor=${LAM} -> ${TAG} ==="
    $PY -u run_ntre_geometry.py --out "$TAG" --groups G3 \
        --pairs all --lambda-anchor "$LAM" 2>&1 | tee "${OUT}_anchor_${LAM}.log"
  done
else
  echo "unknown mode: $MODE (check|full|score|anchor)" >&2
  exit 2
fi
