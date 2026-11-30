#!/usr/bin/env bash
# Frozen C3 plan, three geometry outputs (A: I0, B: C3 free rigid, C: anchored).
# No OT is re-solved, nothing is retrained, no parameter is scanned.
set -euo pipefail
cd "$(dirname "$0")/.."

PY=${AGGREG_PYTHON:-$(command -v python)}
CFG=configs/c3_pose_constraint.yaml

# 1) interface check on two pairs (fast, writes to _iface)
$PY -u run_c3_pose_constraint.py --config $CFG \
    --datasets dev,embryo2 \
    --pairs shift_n1024_f4-8_k0_p0001,emb2_n1024_f4-8_k0_p0001 \
    --out outputs/c3_pose_constraint_v1/_iface --no-skip
$PY -u eval_c3_pose_constraint.py --config $CFG \
    --out outputs/c3_pose_constraint_v1/_iface

# 2) full run: 12 dev + 12 embryo2 pairs, all three groups
$PY -u run_c3_pose_constraint.py --config $CFG --datasets dev,embryo2

# 3) scoring, tables, figures
$PY -u eval_c3_pose_constraint.py --config $CFG

echo "--- summary ---"
cat outputs/c3_pose_constraint_v1/summary.csv
echo "--- paired effects ---"
cat outputs/c3_pose_constraint_v1/paired_effects.csv
echo "--- anchor gate ---"
cat outputs/c3_pose_constraint_v1/anchor_gate.csv
