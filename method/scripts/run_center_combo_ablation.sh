#!/usr/bin/env bash
# Centre-point geometry x multi-view x final rigid tail (2x2 combination).
# Run from the repo root. Nothing is trained; only inference + the frozen
# 5-step rigid tail.
set -euo pipefail

cd "$(dirname "$0")/.."

PY=${AGGREG_PYTHON:-${PY:-$(command -v python)}}
CFG=configs/center_combo_ablation.yaml
OUT=outputs/center_combo_ablation_v1

# 1) interface check: C1/C2 reuse+export must equal a forced recompute
$PY -u run_center_combo_ablation.py --config $CFG --datasets dev,embryo2 \
  --groups C1,C2 \
  --pairs shift_n1024_f4-8_k0_p0001,emb2_n1024_f4-8_k0_p0001 \
  --out ${OUT}/_iface_reuse --no-skip
$PY -u run_center_combo_ablation.py --config $CFG --datasets dev,embryo2 \
  --groups C1,C2 --force-multi \
  --pairs shift_n1024_f4-8_k0_p0001,emb2_n1024_f4-8_k0_p0001 \
  --out ${OUT}/_iface_force --no-skip
$PY -u run_center_combo_ablation.py --config $CFG --datasets dev,embryo2 \
  --groups C3,C4 \
  --pairs shift_n1024_f4-8_k0_p0001,emb2_n1024_f4-8_k0_p0001 \
  --out ${OUT}/_iface_fine --no-skip

# 2) full run: 4 groups x 12 pairs x 2 datasets
#    C1 comes from the locked ablation cache, C2 is exported from C1's
#    theta_start, C3/C4 share ONE fine-only upstream solve per pair.
$PY -u run_center_combo_ablation.py --config $CFG --datasets dev,embryo2 \
  --groups all 2>&1 | tee ${OUT}/_run.log

# 3) scoring (the only step that opens supervision.npz)
$PY -u eval_center_combo_ablation.py --config $CFG

echo "done -> $OUT/{per_pair,summary,strata,paired_effects}.csv"
