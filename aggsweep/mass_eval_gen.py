"""mass_eval.py generalized: B-side mass estimate accuracy vs true n_cells.

Usage: python mass_eval_gen.py --input <single-cell h5ad> --runs <run dir> --out <csv>
Same variants (Md / Mg / Mdg / M2) and r<2 -> uniform rule as paste_adapter/mass_eval.
"""
import argparse
import glob
import json
import os

import anndata as ad
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from scipy.stats import spearmanr

p = argparse.ArgumentParser()
p.add_argument("--input", required=True)
p.add_argument("--runs", required=True)
p.add_argument("--out", required=True)
a = p.parse_args()

A = ad.read_h5ad(a.input)
medA = float(np.median(np.asarray(A.X.sum(1)).ravel()))
xyA = np.asarray(A.obsm["spatial"], dtype=np.float64)
nnA = float(np.median(cKDTree(xyA).query(xyA, k=2)[0][:, 1]))
print(f"median A cell total counts = {medA:.1f}   NN_med(A) = {nnA:.5f}")

rows = []
for d in sorted(glob.glob(os.path.join(a.runs, "f*_*_s*"))):
    meta = json.load(open(os.path.join(d, "meta.json")))
    B = ad.read_h5ad(os.path.join(d, "B.h5ad"))
    xyB = np.asarray(B.obsm["spatial"], dtype=np.float64)
    true = B.obs["n_cells"].to_numpy(dtype=float)
    tot = np.asarray(B.X.sum(1)).ravel().astype(np.float64)
    r = float(np.median(cKDTree(xyB).query(xyB, k=2)[0][:, 1]) / nnA)

    m_md = np.maximum(1.0, np.round(tot / medA))
    pred_icp = np.load(os.path.join(d, "pred_icp.npy"))
    nn = cKDTree(xyB).query(pred_icp)[1]
    m_mg = np.bincount(nn, minlength=B.n_obs).astype(float) + 0.5
    g = np.sqrt((m_md / m_md.sum()) * (m_mg / m_mg.sum()))
    m_mdg = g / g.sum()
    m_m2 = tot

    est = {"Md": m_md, "Mg": m_mg, "Mdg": m_mdg, "M2": m_m2}
    for name, m in est.items():
        use_uniform = r < 2.0 and name in ("Md", "Mg", "Mdg")
        mh = np.full(B.n_obs, 1.0 / B.n_obs) if use_uniform else m / m.sum()
        t = true / true.sum()
        rows.append(dict(run=os.path.basename(d), method=name, deform=meta["deform"],
                         factor=meta["factor"], seed=meta["seed"], r=r,
                         uniform=use_uniform,
                         spearman=float(spearmanr(mh, true)[0]),
                         rel_l1=float(np.abs(mh - t).sum())))
    print(os.path.basename(d), f"r={r:.2f}", flush=True)
df = pd.DataFrame(rows)
df.to_csv(a.out, index=False)
pd.set_option("display.width", 200)
print(df.groupby(["factor", "method"])[["r", "spearman", "rel_l1"]].mean().round(3).to_string())
