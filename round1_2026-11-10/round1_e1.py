#!/usr/bin/env python
"""Round 1 Question 2b: E1 estimator accuracy vs true n_cells.

E1 (spec 2a):  n_hat_spot = sum_counts_spot / median_cell_counts_A
Uses only B-side observed counts and an A-side depth statistic (median);
never uses true n_cells except for evaluation.
Scope: seqfish_z2, factors {4,8}, rigid, seeds {0,1,2}.
Output: round1_2026-11-10/e1_accuracy.csv (one row per run).
"""
import argparse
import hashlib
import json
import os
import sys
import time

import anndata as ad
import numpy as np
from scipy.stats import spearmanr

p = argparse.ArgumentParser()
p.add_argument("--runs-root", default="runs/seqfish_z2")
p.add_argument("--input", default="data/seqfish_s1_z2.h5ad")
p.add_argument("--out", default="round1_2026-11-10/e1_accuracy.csv")
a = p.parse_args()

runs = [f"f{f}_rigid_s{s}" for f in (4, 8) for s in (0, 1, 2)]
A = ad.read_h5ad(a.input)
medA = float(np.median(np.asarray(A.X.sum(1)).ravel()))
print(f"median_cell_counts_A = {medA:.3f}", flush=True)

rows = []
for run in runs:
    B = ad.read_h5ad(os.path.join(a.runs_root, run, "B.h5ad"))
    n_true = np.asarray(B.obs["n_cells"], dtype=np.float64)
    n_hat = np.asarray(B.X.sum(1)).ravel() / medA
    rho = float(spearmanr(n_hat, n_true).statistic)
    rel_l1 = float(np.mean(np.abs(n_hat - n_true)) / np.mean(n_true))
    rows.append(dict(run=run, factor=int(run[1]), seed=int(run[-1]),
                     n_spots=int(B.n_obs), median_cell_counts_A=medA,
                     spearman=rho, rel_l1=rel_l1,
                     n_cells_min=float(n_true.min()), n_cells_max=float(n_true.max())))
    print(run, f"spearman={rho:.4f} rel_l1={rel_l1:.4f} "
               f"n_cells[{n_true.min():.0f},{n_true.max():.0f}]", flush=True)

os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
import csv
with open(a.out, "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
    w.writeheader()
    w.writerows(rows)
print("saved", a.out, flush=True)
