#!/bin/bash
# MOSTA f4/f8 rigid x 3 seeds: PASTE M0 (uniform) / M1 (oracle cells) / Mdg (massdg)
# Sequential to avoid memory contention. Log: logs/paste_mosta_mass.log
cd "$(dirname "$0")/.." || exit 1
PY=venv/bin/python
set -x
$PY aggsweep/paste_adapter.py --runs runs/mosta_crop --input data/mosta_e165_crop.h5ad \
    --mass uniform --method-name paste      || exit 1
$PY aggsweep/paste_adapter.py --runs runs/mosta_crop --input data/mosta_e165_crop.h5ad \
    --mass cells   --method-name paste_mass || exit 1
$PY aggsweep/paste_adapter.py --runs runs/mosta_crop --input data/mosta_e165_crop.h5ad \
    --mass massdg  --method-name paste_massdg || exit 1
echo ALL_DONE
