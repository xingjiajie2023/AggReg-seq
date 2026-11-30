#!/bin/bash
# Canonical Stage-2 runs, seqFISH z2: U (uniform) / T (counts) / O (oracle) at coord-scale=match,
# plus the same-resolution control R. Preds go to preds/2026-11-09/<dataset>/ (run dirs untouched).
# pi saved for Stage-0 UNIFORM checks; sidecar pred_meta_*.json records params/hash/runtime.
cd "$(dirname "$0")/.." || exit 1
PY=venv/bin/python
BASE="--coord-scale match --alpha 0.1 --n-hvg 2000 --save-pi"
mkdir -p preds/2026-11-09/seqfish_z2 preds/2026-11-09/seqfish_z2_same logs

start() {  # $1 = log name, rest = command
    local log=$1; shift
    nohup "$@" > "logs/$log" 2>&1 < /dev/null &
    echo "started $log pid=$!"
}

start stage2_U.log $PY aggsweep/paste_adapter.py --runs runs/seqfish_z2 \
    --input data/seqfish_s1_z2.h5ad $BASE --mass uniform --method-name paste_U \
    --pred-dir preds/2026-11-09/seqfish_z2

start stage2_T.log $PY aggsweep/paste_adapter.py --runs runs/seqfish_z2 \
    --input data/seqfish_s1_z2.h5ad $BASE --mass counts --method-name paste_T \
    --pred-dir preds/2026-11-09/seqfish_z2

start stage2_O.log $PY aggsweep/paste_adapter.py --runs runs/seqfish_z2 \
    --input data/seqfish_s1_z2.h5ad $BASE --mass cells --method-name paste_O \
    --pred-dir preds/2026-11-09/seqfish_z2

start stage2_R.log $PY aggsweep/paste_adapter.py --runs runs/seqfish_z2_same \
    --input data/seqfish_s1_z2.h5ad $BASE --mass uniform --method-name paste_R \
    --pred-dir preds/2026-11-09/seqfish_z2_same

wait
echo ALL_DONE
