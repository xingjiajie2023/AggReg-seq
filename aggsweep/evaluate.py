#!/usr/bin/env python
"""Score pred_<method>.npy in every run dir against the known ground truth.

Contract: pred_<method>.npy is (n_cells, 2): where the method puts each A cell in B's frame
(same row order as the input h5ad that simulate.py used; see truth.npz a_xy).
Built-in references: 'ceiling' (true spot centre) and 'identity' (no alignment).

Metrics (per run, then mean/std over seeds):
  nTRE      mean error / bbox diagonal of A (nTRE_med: median; robust to one failed seed)
  PCKabs    fraction with error < --pck-abs x diagonal (the one to compare ACROSS factors)
  label_rel label_acc divided by the ceiling's label_acc (removes the purity loss from aggregation)
  NOTE: TRE_tile / PCK1 use the spot edge as unit, which grows with the factor: not comparable across factors.
  TRE_tile  mean error / spot edge length
  PCK1      fraction of cells with error < 1 spot edge
  hit1      nearest B spot to the prediction is the true spot
  label_acc B-spot majority label (nearest spot to prediction) == A cell label,
            counted only over labels with >= --min-label-count cells
"""
import argparse, glob, json, os
import numpy as np, pandas as pd
from scipy.spatial import cKDTree


def score(pred, T, spot_label, keep, pck_abs):
    err = np.linalg.norm(pred - T["gt"], axis=1)
    nn = cKDTree(T["b_xy"]).query(pred)[1]
    tile = float(T["tile"])
    diag = float(T["diag"])
    return dict(nTRE=err.mean() / diag, nTRE_med=np.median(err) / diag,
                PCKabs=(err < pck_abs * diag).mean(), TRE_tile=err.mean() / tile,
                PCK1=(err < tile).mean(), hit1=(nn == T["spot_of_cell"]).mean(),
                label_acc=(spot_label[nn] == T["a_label"])[keep].mean())


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--runs", required=True)
    p.add_argument("--min-label-count", type=int, default=100)
    p.add_argument("--pck-abs", type=float, default=0.01,
                   help="absolute PCK threshold as a fraction of the bbox diagonal (comparable across factors)")
    p.add_argument("--methods", nargs="*", help="default: every pred_*.npy found")
    p.add_argument("--out", default=None, help="csv prefix (default <runs>/results)")
    p.add_argument("--pred-dir", default=None,
                   help="read preds from <pred-dir>/<run>/pred_*.npy instead of the run dir")
    a = p.parse_args()

    dirs = sorted(os.path.dirname(f) for f in glob.glob(os.path.join(a.runs, "*", "truth.npz")))
    if not dirs:
        raise SystemExit("no runs found")
    methods = a.methods or sorted({os.path.basename(f)[5:-4] for d in
                                   ([os.path.join(a.pred_dir, os.path.basename(x)) for x in dirs]
                                    if a.pred_dir else dirs)
                                   for f in glob.glob(os.path.join(d, "pred_*.npy"))})
    rows, excluded = [], None
    for d in dirs:
        T = np.load(os.path.join(d, "truth.npz"))
        meta = json.load(open(os.path.join(d, "meta.json")))
        lab = T["a_label"]
        vc = pd.Series(lab).value_counts()
        if excluded is None:
            excluded = vc[vc < a.min_label_count]
        keep = np.isin(lab, vc[vc >= a.min_label_count].index)
        if "b_label" in T.files:
            sp_lab = T["b_label"]
        else:  # runs made by the first version of simulate.py (every B spot contains >=1 A cell)
            sp_lab = (pd.DataFrame({"s": T["spot_of_cell"], "l": lab}).groupby(["s", "l"]).size()
                      .reset_index(name="n").sort_values(["s", "n"], ascending=[True, False])
                      .drop_duplicates("s").sort_values("s")["l"].to_numpy())
        preds = {"ceiling": T["b_xy"][T["spot_of_cell"]], "identity": T["a_xy"]}
        pdir = os.path.join(a.pred_dir, os.path.basename(d)) if a.pred_dir else d
        for m in methods:
            f = os.path.join(pdir, f"pred_{m}.npy")
            if os.path.exists(f):
                pr = np.load(f)
                if pr.shape != T["gt"].shape:
                    print(f"SKIP {m} in {d}: shape {pr.shape} != {T['gt'].shape}")
                    continue
                preds[m] = pr
            else:
                print(f"missing pred_{m}.npy in {pdir}")
        for m, pr in preds.items():
            rows.append(dict(method=m, deform=meta["deform"], factor=meta["factor"], seed=meta["seed"],
                             n_spots=meta["n_spots"], cells_per_spot=meta["cells_per_spot_mean"],
                             **score(pr, T, sp_lab, keep, a.pck_abs)))
    df = pd.DataFrame(rows)
    pre = a.out or os.path.join(a.runs, "results")
    key = ["deform", "factor", "seed"]
    ceil = df[df.method == "ceiling"].set_index(key)["label_acc"]
    df["label_rel"] = df["label_acc"].to_numpy() / ceil.reindex(pd.MultiIndex.from_frame(df[key])).to_numpy()
    df.to_csv(pre + "_per_run.csv", index=False)
    mets = ["nTRE", "nTRE_med", "PCKabs", "TRE_tile", "PCK1", "hit1", "label_acc", "label_rel"]
    g = df.groupby(["deform", "method", "factor"])
    agg = g[mets].mean().join(g[mets].std().add_suffix("_sd")).join(
        g[["n_spots", "cells_per_spot"]].mean()).reset_index()
    agg.to_csv(pre + "_summary.csv", index=False)
    pd.set_option("display.width", 250, "display.max_columns", 30)
    print(agg.round(4).to_string(index=False))
    print(f"\nlabel_acc excludes labels with < {a.min_label_count} cells:")
    print(excluded.to_string() if len(excluded) else "  (none)")


if __name__ == "__main__":
    main()
