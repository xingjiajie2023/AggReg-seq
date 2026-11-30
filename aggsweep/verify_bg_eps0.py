#!/usr/bin/env python
"""Verify simulate_bg.py with --bg-eps 0 against the existing runs.

Counts / assignment / labels must be BITWISE identical; coordinates may differ by
floating-point last-bit noise (environment-level ULP), reported as max abs diff
and required to be <= 1e-12.
"""
import json
import os
import sys

import numpy as np
import anndata as ad
import scipy.sparse as sp

ATOL = 1e-12


def cmp_run(new_dir, ref_dir):
    bad, rows = [], []
    Bn = ad.read_h5ad(os.path.join(new_dir, "B.h5ad"))
    Br = ad.read_h5ad(os.path.join(ref_dir, "B.h5ad"))
    Xn = sp.csr_matrix(Bn.X) if sp.issparse(Bn.X) else sp.csr_matrix(np.asarray(Bn.X))
    Xr = sp.csr_matrix(Br.X) if sp.issparse(Br.X) else sp.csr_matrix(np.asarray(Br.X))
    exact = {
        "shape": Xn.shape == Xr.shape,
        "counts.data": np.array_equal(Xn.data, Xr.data),
        "counts.indices": np.array_equal(Xn.indices, Xr.indices),
        "counts.indptr": np.array_equal(Xn.indptr, Xr.indptr),
        "obs.n_cells": np.array_equal(Bn.obs["n_cells"].to_numpy(), Br.obs["n_cells"].to_numpy()),
        "obs.label": np.array_equal(Bn.obs["label"].astype(str).to_numpy(), Br.obs["label"].astype(str).to_numpy()),
    }
    Tn, Tr = np.load(os.path.join(new_dir, "truth.npz")), np.load(os.path.join(ref_dir, "truth.npz"))
    exact["truth.spot_of_cell"] = np.array_equal(np.asarray(Tn["spot_of_cell"]), np.asarray(Tr["spot_of_cell"]))
    exact["truth.a_xy"] = np.array_equal(np.asarray(Tn["a_xy"]), np.asarray(Tr["a_xy"]))
    exact["truth.a_label"] = np.array_equal(np.asarray(Tn["a_label"]), np.asarray(Tr["a_label"]))
    if "b_label" in Tr.files:  # older runs (simulate v1) have no b_label
        exact["truth.b_label"] = np.array_equal(np.asarray(Tn["b_label"]), np.asarray(Tr["b_label"]))
    exact["truth.tile/diag/pitch"] = all(float(Tn[k]) == float(Tr[k]) for k in ["tile", "diag", "pitch"])
    near = {}
    for k in ["b_xy", "gt"]:
        d = float(np.abs(np.asarray(Tn[k]) - np.asarray(Tr[k])).max())
        near[f"truth.{k}"] = d
    dsp = float(np.abs(np.asarray(Bn.obsm["spatial"]) - np.asarray(Br.obsm["spatial"])).max())
    near["obsm.spatial"] = dsp
    mn, mr = json.load(open(os.path.join(new_dir, "meta.json"))), json.load(open(os.path.join(ref_dir, "meta.json")))
    for k in ["factor", "deform", "seed", "tile", "pitch", "diag", "n_cells", "n_spots",
              "cells_per_spot_mean", "cells_per_spot_median", "thin", "deform_params"]:
        exact[f"meta.{k}"] = (mn[k] == mr[k])
    bad += [k for k, v in exact.items() if not v]
    bad += [f"{k}={v:.2e}" for k, v in near.items() if v > ATOL]
    print(f"{os.path.basename(new_dir)} vs {os.path.basename(ref_dir)}: "
          f"{'PASS' if not bad else 'FAIL ' + str(bad)}  "
          f"(exact {len(exact)}, coord max|diff| {max(near.values()):.2e})  [meta.bg_eps={mn.get('bg_eps')}]")
    return not bad


if __name__ == "__main__":
    a = cmp_run("tmp_eps0/f4_rigid_s0", "runs/seqfish_z2/f4_rigid_s0")
    b = cmp_run("tmp_eps0_same/f8_rigid_s0", "runs/seqfish_z2_same/f8_rigid_s0")
    print("OVERALL:", "PASS" if (a and b) else "FAIL")
    sys.exit(0 if (a and b) else 1)
