#!/usr/bin/env bash
# P5 stage C: one-seed four-arm pilot (B0/B1/B2/B3), full P3 schedule only.
# All outputs go to a NEW directory; P0-P4 artifacts are never touched.
set -euo pipefail

cd "$(dirname "$0")/.."
PY=${AGGREG_PYTHON:-$(command -v python)}
OUT=outputs/p5_cost/pilot/seed0
mkdir -p "$OUT" scripts

{
  echo "date: $(date -Is)"
  echo "cwd: $(pwd)"
  echo "python: $PY"
  echo "config: configs/p5_cost.yaml"
  echo "b0: $PY eval_p5.py --arm b0 --seed 0 --out $OUT/b0"
  for A in b1 b2 b3; do
    echo "$A train: $PY train_p5_cost.py --arm $A --seed 0 --out $OUT/$A"
    echo "$A eval : $PY eval_p5.py --arm $A --seed 0 --ckpt $OUT/$A/best.pt --out $OUT/$A/eval_best"
  done
} > "$OUT/commands.txt"

echo "=== B0 (frozen A0 + original P3, no network) ===" | tee "$OUT/pilot.log"
$PY -u eval_p5.py --arm b0 --seed 0 --out "$OUT/b0" 2>&1 | tee -a "$OUT/pilot.log"

for A in b1 b2 b3; do
  mkdir -p "$OUT/$A"
  if [ -f "$OUT/$A/last.pt" ]; then
    echo "=== $A train: reusing existing last.pt (idempotent resume) ===" \
        | tee -a "$OUT/pilot.log"
  else
    echo "=== $A train ===" | tee -a "$OUT/pilot.log"
    $PY -u train_p5_cost.py --arm "$A" --seed 0 --out "$OUT/$A" \
        > "$OUT/$A/train.log" 2>&1
    tail -4 "$OUT/$A/train.log" | tee -a "$OUT/pilot.log"
  fi
  CK="$OUT/$A/best.pt"
  WHICH=best
  if [ ! -f "$CK" ]; then
    CK="$OUT/$A/last.pt"
    WHICH=last
    echo "$A: no eligible best.pt, evaluating last.pt" | tee -a "$OUT/pilot.log"
  fi
  echo "=== $A eval ($WHICH) ===" | tee -a "$OUT/pilot.log"
  $PY -u eval_p5.py --arm "$A" --seed 0 --ckpt "$CK" \
      --which "$WHICH" --out "$OUT/$A/eval_$WHICH" \
      2>&1 | tee -a "$OUT/pilot.log"
done

echo "=== pilot finished $(date -Is) ===" | tee -a "$OUT/pilot.log"
