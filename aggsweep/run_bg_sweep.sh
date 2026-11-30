#!/bin/bash
# Background-count sensitivity sweep (seqFISH z2, rigid, factors 1/4/8, seeds 0/1/2,
# eps in {0, 0.1, 0.3, 0.6}).
#
#   runs/bg_sweep_2026-11-10/e0XX/{main,same}/f{f}_rigid_s{s}/
#
# Stage 1: simulate_bg (all 72 run dirs)
# Stage 2: ICP on main roots
# Stage 3: PASTE U (uniform) / O (cells) on main roots; PASTE R (uniform) on same roots, f8 only
# Stage 4: evaluate.py per root
# Existing runs/ and preds/ are never touched.
set -u
cd "$(dirname "$0")/.." || exit 1
PY=venv/bin/python
IN=data/seqfish_s1_z2.h5ad
LABEL=celltype_mapped_refined
BASE=runs/bg_sweep_2026-11-10
LOGS=logs/bg_sweep_2026-11-10
mkdir -p "$BASE" "$LOGS"
EPS_LIST="0 0.1 0.3 0.6"

echo "=== stage 1: simulate ==="
for eps in $EPS_LIST; do
    tag=$(awk -v e="$eps" 'BEGIN{printf "e%03d", int(e*100+0.5)}')
    for kind in main same; do
        extra=""
        [ "$kind" = "same" ] && extra="--same-res"
        d="$BASE/$tag/$kind"
        mkdir -p "$d"
        echo "--- simulate eps=$eps $kind -> $d"
        $PY aggsweep/simulate_bg.py --input "$IN" --out "$d" --label-key "$LABEL" \
            --factors 1 4 8 --deforms rigid --seeds 0 1 2 --bg-eps "$eps" $extra \
            || { echo "SIMULATE FAILED eps=$eps $kind"; exit 1; }
    done
done

echo "=== stage 2: ICP (main) ==="
for eps in $EPS_LIST; do
    tag=$(awk -v e="$eps" 'BEGIN{printf "e%03d", int(e*100+0.5)}')
    $PY aggsweep/baseline_icp.py --runs "$BASE/$tag/main" || { echo "ICP FAILED $tag"; exit 1; }
done

echo "=== stage 3: PASTE ==="
TASKS="$LOGS/paste_tasks.txt"
: > "$TASKS"
for eps in $EPS_LIST; do
    tag=$(awk -v e="$eps" 'BEGIN{printf "e%03d", int(e*100+0.5)}')
    for f in 1 4 8; do
        for s in 0 1 2; do
            run="f${f}_rigid_s${s}"
            echo "$PY aggsweep/paste_adapter.py --runs $BASE/$tag/main --input $IN --alpha 0.1 --n-hvg 2000 --coord-scale match --save-pi --only $run --mass uniform --method-name paste_U" >> "$TASKS"
            echo "$PY aggsweep/paste_adapter.py --runs $BASE/$tag/main --input $IN --alpha 0.1 --n-hvg 2000 --coord-scale match --save-pi --only $run --mass cells --method-name paste_O" >> "$TASKS"
        done
    done
    # same-resolution control R: f8 only
    echo "$PY aggsweep/paste_adapter.py --runs $BASE/$tag/same --input $IN --alpha 0.1 --n-hvg 2000 --coord-scale match --save-pi --only f8_rigid_s0 f8_rigid_s1 f8_rigid_s2 --mass uniform --method-name paste_R" >> "$TASKS"
done
echo "paste tasks: $(wc -l < "$TASKS")"
xargs -P 8 -I CMD bash -c "CMD >> $LOGS/paste.log 2>&1" < "$TASKS" || echo "some paste tasks failed (see $LOGS/paste.log)"

echo "=== stage 4: evaluate ==="
for eps in $EPS_LIST; do
    tag=$(awk -v e="$eps" 'BEGIN{printf "e%03d", int(e*100+0.5)}')
    $PY aggsweep/evaluate.py --runs "$BASE/$tag/main" --methods icp paste_U paste_O \
        --pck-abs 0.01 --out "$BASE/$tag/results_main" >> "$LOGS/evaluate.log" 2>&1
    $PY aggsweep/evaluate.py --runs "$BASE/$tag/same" --methods paste_R \
        --pck-abs 0.01 --out "$BASE/$tag/results_same" >> "$LOGS/evaluate.log" 2>&1
    echo "evaluated $tag"
done
echo "ALL_DONE"
