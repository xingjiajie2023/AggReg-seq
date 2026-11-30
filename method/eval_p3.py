#!/usr/bin/env python
"""P3 evaluator: reads saved predictions + truth in a SEPARATE process.

The solver never touched supervision; this script is the only place where
gt / n_cells_fine / spot_of_cell_fine are opened.

  python eval_p3.py --out outputs/p3/run1
"""
from __future__ import annotations

import argparse
import csv
import json
import os
from collections import defaultdict

import numpy as np


def ntre(xy, gt, D):
    err = np.linalg.norm(xy - gt, axis=1) / D
    return {"ntre_mean": float(err.mean()), "ntre_med": float(np.median(err)),
            "p90": float(np.quantile(err, 0.9)),
            "pck_0.01": float((err < 0.01).mean())}


def metrics(pred, entry, sup, meta):
    D = float(meta["diag"])
    gt = np.asarray(sup["gt"])
    pi = pred["pi"].astype(np.float64)
    n, m = pi.shape
    cond = pi * n
    ent = -(np.where(cond > 0, cond * np.log(cond + 1e-30), 0.0)).sum(1)
    n_hat = pred["n_hat"]
    n_true = np.asarray(sup["n_cells_fine"], dtype=float)
    row = {"pair_id": entry["pair_id"], "f_fine": meta["f_fine"],
           "n_source": meta["n_source"]}
    row |= ntre(pred["pred_xy_warp"], gt, D)
    row |= {f"transport_{k}": v for k, v in
            ntre(pred["pred_xy_transport"], gt, D).items()}
    row |= {"capacity_mae": float(np.abs(n_hat - n_true).mean()),
            "capacity_log1p_mae": float(np.abs(np.log1p(n_hat) - np.log1p(n_true)).mean()),
            "capacity_total_relerr": float(abs(n_hat.sum() - n_true.sum()) /
                                           max(n_true.sum(), 1)),
            "correspondence_acc": float((pi.argmax(1) ==
                                         np.asarray(sup["spot_of_cell_fine"])).mean()),
            "plan_row_err": float(np.abs(pi.sum(1) - 1.0 / n).max()),
            "plan_eff_cols": float(np.exp(ent).mean()),
            "ot_calls": int(pred["ot_calls"][0]),
            "walltime": float(pred["walltime"][0])}
    if "pi_coarse" in pred:
        pc = pred["pi_coarse"].astype(np.float64)
        nc = pred["n_hat_coarse"]
        row |= {"coarse_capacity_mae": float(np.abs(nc - np.asarray(
            sup["n_cells_coarse"], float)).mean()),
            "coarse_row_err": float(np.abs(pc.sum(1) - 1.0 / n).max())}
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--manifest-root", default="outputs/manifests_shift_v0")
    ap.add_argument("--split", default="shift_val")
    args = ap.parse_args()
    out = os.path.expanduser(args.out)
    root = os.path.expanduser(args.manifest_root)
    entries = {e["pair_id"]: e for e in
               (json.loads(l) for l in open(os.path.join(root, f"{args.split}.jsonl")))}

    rows = []
    for arm in sorted(os.listdir(out)):
        adir = os.path.join(out, arm)
        if not os.path.isdir(adir) or not arm.startswith("a"):
            continue
        for seed_dir in sorted(os.listdir(adir)):
            for mode in sorted(os.listdir(os.path.join(adir, seed_dir))):
                mdir = os.path.join(adir, seed_dir, mode)
                if not os.path.isdir(mdir):
                    continue
                for pid in sorted(os.listdir(mdir)):
                    pred = np.load(os.path.join(mdir, pid, "predictions.npz"))
                    e = entries[pid]
                    sup = dict(np.load(os.path.join(e["dir"], "supervision.npz")))
                    meta = json.load(open(os.path.join(e["dir"], "meta.json")))
                    r = {"arm": arm, "seed": seed_dir.replace("seed", ""),
                         "mode": mode}
                    r |= metrics(pred, e, sup, meta)
                    rows.append(r)

    # union of keys across rows: native modes have no coarse-view fields
    keys, seen = [], set()
    for r in rows:
        for k in r:
            if k not in seen:
                seen.add(k)
                keys.append(k)
    with open(os.path.join(out, "per_pair.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys, restval="")
        w.writeheader()
        w.writerows(rows)

    # aggregate over seeds and pairs
    agg = defaultdict(lambda: defaultdict(list))
    for r in rows:
        for k, v in r.items():
            if isinstance(v, (int, float)) and not isinstance(v, bool) \
                    and k not in ("f_fine", "n_source"):
                agg[(r["arm"], r["mode"])][k].append(float(v))
    lines = ["| arm | mode | nTRE | nTRE med | p90 | transp | capMAE | corr | eff | OT | wall |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]
    for (arm, mode), d in sorted(agg.items()):
        g = lambda k: float(np.mean(d[k])) if d.get(k) else float("nan")
        lines.append(f"| {arm} | {mode} | {g('ntre_mean'):.4f} | {g('ntre_med'):.4f} | "
                     f"{g('p90'):.4f} | {g('transport_ntre_mean'):.4f} | "
                     f"{g('capacity_mae'):.2f} | {g('correspondence_acc'):.3f} | "
                     f"{g('plan_eff_cols'):.1f} | {g('ot_calls'):.0f} | {g('walltime'):.1f}s |")
    open(os.path.join(out, "SUMMARY.md"), "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))
    # paired deltas vs native_feedback (same arm/seed/pair)
    idx = {(r["arm"], r["seed"], r["pair_id"], r["mode"]): r for r in rows}
    print("\nPaired delta (multiview - native), per pair/seed:")
    for arm in sorted({r["arm"] for r in rows}):
        for base in ("native_feedback", "native_feedback_matched"):
            ds = []
            for (a, s, p, m), r in idx.items():
                if a != arm or m != "shared_transform_multiview":
                    continue
                b = idx.get((a, s, p, base))
                if b:
                    ds.append(r["ntre_mean"] - b["ntre_mean"])
            if ds:
                ds = np.array(ds)
                print(f"  {arm} vs {base}: delta={ds.mean():+.4f} "
                      f"win {(ds<0).sum()}/{len(ds)}")


if __name__ == "__main__":
    main()
