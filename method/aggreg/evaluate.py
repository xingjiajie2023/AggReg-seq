"""Evaluation: reads saved predictions + supervision; truth never enters models."""
from __future__ import annotations

import argparse
import json
import os

import numpy as np


def evaluate_pair(pair_dir, pred_dir):
    from aggreg.data.nested_builder import load_pair
    sup = dict(np.load(os.path.join(pair_dir, "supervision.npz")))
    meta = json.load(open(os.path.join(pair_dir, "meta.json")))
    pred = np.load(os.path.join(pred_dir, "predictions.npz"))
    cap = np.load(os.path.join(pred_dir, "capacity_predictions.npz"))
    D = float(pred["coord_diag"][0])
    gt = np.asarray(sup["gt"])
    n_hat = cap["n_hat"]
    n_true = np.asarray(sup["n_cells_fine"], dtype=float)

    def ntre_stats(xy):
        err = np.linalg.norm(xy - gt, axis=1) / D
        return {"ntre_mean": float(err.mean()), "ntre_med": float(np.median(err)),
                "p90": float(np.quantile(err, 0.9)),
                "pck_0.01": float((err < 0.01).mean())}

    res = {"pair_id": meta["pair_id"], "f_fine": meta["f_fine"],
           "n_source": meta["n_source"], **ntre_stats(pred["pred_xy_warp"])}
    res |= {f"transport_{k}": v for k, v in ntre_stats(pred["pred_xy_transport"]).items()}
    # capacity metrics (plan-truncated plans must not be used here; full plan saved)
    res |= {"capacity_mae": float(np.abs(n_hat - n_true).mean()),
            "capacity_log1p_mae": float(np.abs(np.log1p(n_hat) - np.log1p(n_true)).mean()),
            "capacity_total_relerr": float(abs(n_hat.sum() - n_true.sum()) / max(n_true.sum(), 1)),
            "n_from_plan_mae": float(np.abs(cap["n_from_plan"] - n_true).mean())}
    # correspondence accuracy
    pi = pred["pi"].astype(np.float64)
    soc = np.asarray(sup["spot_of_cell_fine"])
    res["correspondence_acc"] = float((pi.argmax(1) == soc).mean())
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prediction-root", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--output-csv", required=True)
    args = ap.parse_args()
    import csv
    entries = [json.loads(l) for l in open(args.manifest)]
    rows = []
    for e in entries:
        pd_ = os.path.join(args.prediction_root, e["pair_id"])
        rows.append(evaluate_pair(e["dir"], pd_))
    keys = sorted({k for r in rows for k in r})
    with open(args.output_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    agg = {}
    for k in ("ntre_mean", "ntre_med", "transport_ntre_mean", "capacity_log1p_mae",
              "correspondence_acc"):
        vals = [r[k] for r in rows if k in r]
        if vals:
            agg[k] = {"mean": float(np.mean(vals)), "sd": float(np.std(vals))}
    json.dump({"n_pairs": len(rows), "aggregate": agg},
              open(args.output_csv.replace(".csv", "_summary.json"), "w"), indent=1)
    print(json.dumps(agg, indent=1))


if __name__ == "__main__":
    main()
