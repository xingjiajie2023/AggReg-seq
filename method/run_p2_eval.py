#!/usr/bin/env python
"""P2 ablation evaluation: every checkpoint under both feedback settings.

Why two feedback columns: P2 checkpoints do not carry model_flags, and the
inference-time feedback switch alone moves A0 val nTRE 0.0934 -> 0.0249 on the
same weights. Reporting (trained setting) and (flipped setting) side by side
separates "learned with feedback" from "feedback applied at inference".

Shards by seed so several CPU workers can run in parallel:
  python run_p2_eval.py --seeds 0 --out outputs/p2_eval/seed0
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import time

import numpy as np
import torch

from aggreg.data.feature_pca import load_extractor
from aggreg.predict import load_checkpoint, predict_pair

ARMS = ["a0_capacity", "a1_reconstruction", "a2_feedback", "a3_full"]


def ntre(xy, gt, D):
    err = np.linalg.norm(xy - gt, axis=1) / D
    return {"ntre_mean": float(err.mean()), "ntre_med": float(np.median(err)),
            "p90": float(np.quantile(err, 0.9)),
            "pck_0.01": float((err < 0.01).mean())}


def eval_entry(model, e, extractor):
    obs, sup, meta, pred = predict_pair(model, e["dir"], extractor)
    D = float(meta["diag"])
    gt = np.asarray(sup["gt"])
    pi = pred["pi"].numpy().astype(np.float64)
    n, m = pi.shape
    cond = pi * n
    ent = -(np.where(cond > 0, cond * np.log(cond + 1e-30), 0.0)).sum(1)
    n_hat = pred["n_hat"].numpy()
    n_true = np.asarray(sup["n_cells_fine"], dtype=float)
    lib = obs["fine_counts"].sum(1)
    lib_a = max(obs["source_counts"].sum() / max(n, 1), 1e-9)
    proxy = lib / lib_a
    row = {"pair_id": e["pair_id"], "f_fine": meta["f_fine"], "n_source": meta["n_source"]}
    row |= ntre(pred["pred_xy_warp"].numpy(), gt, D)
    row |= {f"transport_{k}": v for k, v in
            ntre(pred["pred_xy_transport"].numpy(), gt, D).items()}
    row |= {"capacity_mae": float(np.abs(n_hat - n_true).mean()),
            "capacity_log1p_mae": float(np.abs(np.log1p(n_hat) - np.log1p(n_true)).mean()),
            "capacity_total_relerr": float(abs(n_hat.sum() - n_true.sum()) / max(n_true.sum(), 1)),
            "baseline_capacity_mae": float(np.abs(proxy - n_true).mean()),
            "correspondence_acc": float((pi.argmax(1) == np.asarray(sup["spot_of_cell_fine"])).mean()),
            "plan_row_err": float(np.abs(pi.sum(1) - 1.0 / n).max()),
            "plan_eff_cols": float(np.exp(ent).mean())}
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest-root", default="outputs/manifests_v0")
    ap.add_argument("--ckpt-root", default="outputs")
    ap.add_argument("--out", required=True)
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--arms", default=",".join(ARMS))
    ap.add_argument("--splits", default="val,test_locked")
    args = ap.parse_args()
    seeds = [int(s) for s in args.seeds.split(",")]
    arms = args.arms.split(",")
    root = os.path.expanduser(args.manifest_root)
    ex = load_extractor(os.path.join(root, "feature_pca.npz"))
    data = {s: [json.loads(l) for l in open(os.path.join(root, f"{s}.jsonl"))]
            for s in args.splits.split(",")}
    out = os.path.expanduser(args.out)
    os.makedirs(out, exist_ok=True)

    rows = []
    for arm in arms:
        for seed in seeds:
            ck_path = os.path.join(os.path.expanduser(args.ckpt_root), arm,
                                   f"seed{seed}", "best.pt")
            if not os.path.exists(ck_path):
                print("missing", ck_path, flush=True)
                continue
            for fb in (False, True):
                t0 = time.time()
                model, ck = load_checkpoint(ck_path, use_feedback=fb)
                for split, entries in data.items():
                    for e in entries:
                        r = {"arm": arm, "seed": seed, "fb": int(fb), "split": split,
                             "ckpt_step": ck.get("step"),
                             "ckpt_val": round(float(ck.get("val_ntre_warp", float("nan"))), 4)}
                        r |= eval_entry(model, e, ex)
                        rows.append(r)
                print(f"{arm} s{seed} fb={int(fb)} done {time.time()-t0:.0f}s", flush=True)

    keys = list(rows[0].keys())
    with open(os.path.join(out, "per_pair.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)

    # seed-aggregated summary
    metrics = ["ntre_mean", "ntre_med", "transport_ntre_mean", "capacity_mae",
               "capacity_log1p_mae", "baseline_capacity_mae", "correspondence_acc",
               "plan_row_err", "plan_eff_cols"]
    summ = []
    for arm in arms:
        for fb in (0, 1):
            for split in data:
                sel = [r for r in rows if r["arm"] == arm and r["fb"] == fb and r["split"] == split]
                if not sel:
                    continue
                s = {"arm": arm, "fb": fb, "split": split, "n_seeds": len({r["seed"] for r in sel}),
                     "n_pairs": len(sel)}
                for k in metrics:
                    vals = [r[k] for r in sel]
                    s[k] = round(float(np.mean(vals)), 4)
                    s[k + "_sd"] = round(float(np.std(vals)), 4)
                summ.append(s)
    with open(os.path.join(out, "summary.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summ[0].keys()))
        w.writeheader()
        w.writerows(summ)

    with open(os.path.join(out, "SUMMARY.md"), "w") as f:
        f.write("| arm | fb | split | nTRE warp | nTRE transp | cap MAE | cap base | acc | eff cols |\n")
        f.write("|---|---|---|---|---|---|---|---|---|\n")
        for s in summ:
            f.write("| {arm} | {fb} | {split} | {ntre_mean:.4f}±{ntre_mean_sd:.4f} | "
                    "{transport_ntre_mean:.4f}±{transport_ntre_mean_sd:.4f} | "
                    "{capacity_mae:.3f} | {baseline_capacity_mae:.3f} | "
                    "{correspondence_acc:.3f} | {plan_eff_cols:.1f} |\n".format(**s))
    print("\n" + open(os.path.join(out, "SUMMARY.md")).read())


if __name__ == "__main__":
    main()
