#!/usr/bin/env bash
# Independent embryo2 frozen test: inputs -> lock -> 5 groups -> scoring.
# Run from the repo root. Nothing here retrains or searches parameters.
set -euo pipefail
cd "$(dirname "$0")/.."

PY=${AGGREG_PYTHON:-${PY:-$(command -v python)}}
SPATEO_PY=${SPATEO_PY:-$PWD/baselines/env_spateo/bin/python}

# 1) build the 12 new tasks (idempotent guard: refuses to overwrite)
if [ ! -f outputs/embryo2_frozen/inputs/manifest.jsonl ]; then
  $PY -u prepare_embryo2_frozen.py --config configs/embryo2_frozen.yaml
fi

# 2) freeze the record BEFORE any model runs
$PY lock_embryo2.py

# 3) four in-repo groups: I0 / C0 / R1 / R2 (+ G3 upstream for audit)
$PY -u run_embryo2_frozen.py

# 4) Spateo in its own isolated env (unmodified run_method.py)
PYTHONPATH=$PWD/baselines/vendor/Spateo \
  $SPATEO_PY -u run_spateo_embryo2.py --pairs all

# 5) unified scoring (the only step that opens supervision.npz)
$PY -u eval_embryo2_frozen.py

echo "DONE -> outputs/embryo2_frozen/"
