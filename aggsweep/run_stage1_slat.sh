#!/bin/bash
# Stage 1: SLAT on seqFISH z2 (24 runs) x {official smooth, no-smooth, same-res control}
cd "$(dirname "$0")/.." || exit 1
PY=env_slat/bin/python
mkdir -p preds/2026-11-09/seqfish_z2 preds/2026-11-09/seqfish_z2_same logs

start() { local log=$1; shift; nohup "$@" > "logs/$log" 2>&1 < /dev/null & echo "started $log pid=$!"; }

start slat_U.log $PY aggsweep/slat_adapter.py --runs runs/seqfish_z2 \
    --input data/seqfish_s1_z2.h5ad --pred-dir preds/2026-11-09/seqfish_z2 \
    --method-name slat_U --smooth

start slat_Unos.log $PY aggsweep/slat_adapter.py --runs runs/seqfish_z2 \
    --input data/seqfish_s1_z2.h5ad --pred-dir preds/2026-11-09/seqfish_z2 \
    --method-name slat_Unos --no-smooth

start slat_R.log $PY aggsweep/slat_adapter.py --runs runs/seqfish_z2_same \
    --input data/seqfish_s1_z2.h5ad --pred-dir preds/2026-11-09/seqfish_z2_same \
    --method-name slat_R --smooth

wait
echo ALL_DONE
