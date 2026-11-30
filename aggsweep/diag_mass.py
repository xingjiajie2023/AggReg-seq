"""Step 3 diagnostics for the mass experiment (read-only, no PASTE reruns).

Per run and per method (M0=aligned-uniform, M1=cells, M2=counts):
  - nTRE_med            median error / bbox diagonal
  - gap_med             nTRE_med - ceiling's nTRE_med of the same run
  - mismatch rate       1 - hit1
  - mm_dist_tile        median distance between predicted nearest spot and the true
                        spot, in spot-edge units, over mismatched cells only
  - load_spear          Spearman(#A cells assigned to spot, spot n_cells)
  - proxy_spear/pear    Spearman/Pearson(spot total counts, spot n_cells)
Writes runs/seqfish_z2/diag_mass.csv.
"""
import glob
import json
import os

import anndata as ad
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from scipy.stats import pearsonr, spearmanr

METHODS = {"M0": "pred_paste_bal.npy", "M1": "pred_paste_mass.npy", "M2": "pred_paste_massc.npy"}

rows = []
for d in sorted(glob.glob("runs/seqfish_z2/f*_*_s*")):
    T = np.load(os.path.join(d, "truth.npz"))
    meta = json.load(open(os.path.join(d, "meta.json")))
    B = ad.read_h5ad(os.path.join(d, "B.h5ad"))
    n_cells = B.obs["n_cells"].to_numpy(dtype=float)
    rowsums = np.asarray(B.X.sum(1)).ravel().astype(float)
    b_xy, tile, diag = T["b_xy"], float(T["tile"]), float(T["diag"])
    true = T["spot_of_cell"]
    tree = cKDTree(b_xy)
    proxy_spear = float(spearmanr(rowsums, n_cells)[0])
    proxy_pear = float(pearsonr(rowsums, n_cells)[0])

    # ceiling per run
    ceil_med = float(np.median(np.linalg.norm(T["b_xy"][true] - T["gt"], axis=1)) / diag)

    for m, fname in METHODS.items():
        p = os.path.join(d, fname)
        if not os.path.exists(p):
            continue
        pr = np.load(p)
        err = np.linalg.norm(pr - T["gt"], axis=1)
        ntre_med = float(np.median(err) / diag)
        nn = tree.query(pr)[1]
        mm = nn != true
        rate = float(mm.mean())
        if mm.any():
            dmed = float(np.median(np.linalg.norm(b_xy[nn[mm]] - b_xy[true[mm]], axis=1) / tile))
        else:
            dmed = 0.0
        load = np.bincount(nn, minlength=len(b_xy)).astype(float)
        load_spear = float(spearmanr(load, n_cells)[0])
        rows.append(dict(run=os.path.basename(d), method=m, deform=meta["deform"],
                         factor=meta["factor"], seed=meta["seed"],
                         ntre_med=ntre_med, gap_med=ntre_med - ceil_med,
                         mismatch=rate, mm_dist_tile=dmed, load_spear=load_spear,
                         proxy_spear=proxy_spear, proxy_pear=proxy_pear))

df = pd.DataFrame(rows)
df.to_csv("runs/seqfish_z2/diag_mass.csv", index=False)
pd.set_option("display.width", 220)
g = df.groupby(["method", "deform", "factor"])
print(g[["ntre_med", "gap_med", "mismatch", "mm_dist_tile", "load_spear", "proxy_spear", "proxy_pear"]]
      .mean().round(4).to_string())
