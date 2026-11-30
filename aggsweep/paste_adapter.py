#!/usr/bin/env python
"""PASTE baseline -> pred_paste.npy, drop-in for evaluate.py.

For each run dir produced by simulate.py:
  A = the original single-cell slice (--input), used by every run
  B = <run>/B.h5ad (aggregated spots)

PASTE (pairwise_align) returns the transport plan pi between A and B.  A cell's
position in B's frame is the pi-weighted mean of B spot coordinates:

    pred = (pi @ B_xy) / pi.sum(1, keepdims=True)

We do NOT call paste.visualization.generalized_procrustes_analysis, because for a
single pair it would additionally fit a global rotation on top of pi, which the
evaluation contract (pred = where A cell lands in B's frame) does not want.

Preprocessing (PASTE's own tutorial convention): CP10K + log1p on both slices,
optional HVG subset chosen on A only.
"""
import argparse
import glob
import hashlib
import json
import os
import sys
import time

import numpy as np
import pandas as pd
import anndata as ad
import scipy.sparse as sp
from scipy.spatial import cKDTree

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paste_compat import patch_paste  # noqa: E402

patch_paste()
from paste import pairwise_align  # noqa: E402


def lognorm(X):
    X = sp.csr_matrix(X, dtype=np.float32)
    tot = np.asarray(X.sum(1)).ravel()
    tot[tot == 0] = 1.0
    X = sp.diags(1e4 / tot) @ X
    X.data = np.log1p(X.data).astype(np.float32)
    return X.tocsr()


def pick_hvg(X, n):
    """Top-n genes by variance of log-normalised expression (mean floor to drop noise)."""
    if n <= 0 or n >= X.shape[1]:
        return np.arange(X.shape[1])
    mean = np.asarray(X.mean(0)).ravel()
    sq = np.asarray(X.multiply(X).mean(0)).ravel()
    var = sq - mean ** 2
    var[mean < 0.01] = -np.inf
    return np.sort(np.argsort(-var)[:n])


def scale_coords(A_xy, B_xy, mode, M_mean=None):
    if mode == "raw":
        return A_xy, B_xy, 1.0
    # put both slices on a common, factor-independent scale: B bbox diagonal -> 1
    d = np.linalg.norm(np.ptp(np.vstack([A_xy, B_xy]), axis=0))
    if mode == "unit":
        return A_xy / d, B_xy / d, d
    # mode == "match": rescale coordinates so mean spatial distance equals mean
    # expression distance, making alpha a meaningful mixing weight
    sub = slice(0, min(2000, len(A_xy))), slice(0, min(2000, len(B_xy)))
    Da = np.linalg.norm(A_xy[sub[0]][:, None] - A_xy[sub[0]][None, :], axis=2).mean()
    if M_mean is None or not np.isfinite(M_mean) or Da <= 0:
        return A_xy, B_xy, 1.0
    s = np.sqrt(M_mean / Da)
    return A_xy * s, B_xy * s, s


def nn_median(xy):
    """Median nearest-neighbour distance."""
    d = cKDTree(np.asarray(xy, dtype=np.float64)).query(xy, k=2)[0][:, 1]
    d = d[d > 0]
    return float(np.median(d))


def est_mass(mode, B, xyB_raw, d, medA_counts):
    """Un-normalised B-side mass estimate. Returns (mass, info dict)."""
    if mode == "massd":
        tot = np.asarray(B.X.sum(1)).ravel().astype(np.float64)
        m = np.maximum(1.0, np.round(tot / medA_counts))
        return m, dict(kind="counts/medianA")
    if mode == "massg":
        pred_icp = np.load(os.path.join(d, "pred_icp.npy"))
        nn = cKDTree(xyB_raw).query(pred_icp)[1]
        cnt = np.bincount(nn, minlength=B.n_obs).astype(np.float64)
        return cnt + 0.5, dict(kind="icp_load+0.5")
    if mode == "massdg":
        md, _ = est_mass("massd", B, xyB_raw, d, medA_counts)
        mg, _ = est_mass("massg", B, xyB_raw, d, medA_counts)
        md = md / md.sum()
        mg = mg / mg.sum()
        g = np.sqrt(md * mg)
        return g, dict(kind="geo(massd, massg)")
    raise ValueError(mode)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--runs", required=True)
    p.add_argument("--input", required=True, help="single-cell h5ad that simulate.py used")
    p.add_argument("--alpha", type=float, default=0.1)
    p.add_argument("--n-hvg", type=int, default=2000, help="0 = all genes")
    p.add_argument("--coord-scale", choices=["raw", "unit", "match"], default="match")
    p.add_argument("--mass", choices=["uniform", "cells", "counts", "check",
                                      "massd", "massg", "massdg"], default="uniform",
                   help="B-side marginal: uniform (default, unchanged), cells (proportional to obs n_cells), "
                        "counts (proportional to row sums of B.X), massd (row sums / median A cell total counts, "
                        "rounded, min 1), massg (ICP load + 0.5), massdg (geometric mean of massd and massg), "
                        "check (verify explicit uniform == default and save nothing). "
                        "massd/massg/massdg fall back to uniform when r = NN_med(B)/NN_med(A) < 2. "
                        "A-side stays uniform in all modes.")
    p.add_argument("--method-name", default=None,
                   help="default: paste (uniform) / paste_mass (cells) / paste_massc (counts) / "
                        "paste_massd / paste_massg / paste_massdg")
    p.add_argument("--only", nargs="*", help="restrict to these run dir names")
    p.add_argument("--force", action="store_true", help="recompute existing pred files")
    p.add_argument("--pred-dir", default=None,
                   help="write preds here (mirroring run dir names) instead of the run dir; "
                        "keeps the original run dirs untouched")
    p.add_argument("--save-pi", action="store_true",
                   help="also save the transport plan pi_<method>.npy for QC")
    a = p.parse_args()

    script_sha = hashlib.sha256(open(os.path.abspath(__file__), "rb").read()).hexdigest()[:16]
    cmdline = " ".join(sys.argv)

    if a.method_name is None:
        a.method_name = {"uniform": "paste", "cells": "paste_mass", "counts": "paste_massc",
                         "massd": "paste_massd", "massg": "paste_massg", "massdg": "paste_massdg",
                         "check": "paste"}[a.mass]

    A = ad.read_h5ad(a.input)
    Ax = lognorm(A.X)
    xyA = np.asarray(A.obsm["spatial"], dtype=np.float64)
    genes = np.asarray(A.var_names)
    medA_counts = float(np.median(np.asarray(A.X.sum(1)).ravel()))
    nnA = nn_median(xyA)

    dirs = sorted(os.path.dirname(f) for f in glob.glob(os.path.join(a.runs, "*", "truth.npz")))
    if a.only:
        dirs = [d for d in dirs if os.path.basename(d) in set(a.only)]
    if not dirs:
        raise SystemExit("no run dirs")

    hvg = pick_hvg(Ax, a.n_hvg)
    print(f"A {A.shape}  genes kept {len(hvg)}  coord_scale={a.coord_scale}  alpha={a.alpha}")
    print(f"{len(dirs)} run dirs")

    for d in dirs:
        run_name = os.path.basename(d)
        out_dir = os.path.join(a.pred_dir, run_name) if a.pred_dir else d
        os.makedirs(out_dir, exist_ok=True)
        out = os.path.join(out_dir, f"pred_{a.method_name}.npy")
        if os.path.exists(out) and not a.force and a.mass != "check":
            print(f"skip {run_name} (exists)")
            continue
        t_start = time.time()
        B = ad.read_h5ad(os.path.join(d, "B.h5ad"))
        meta = json.load(open(os.path.join(d, "meta.json")))

        # same-res control: A is the aggregated A.h5ad in the run dir
        a_path = os.path.join(d, "A.h5ad")
        if os.path.exists(a_path):
            AA = ad.read_h5ad(a_path)
            Axr = lognorm(AA.X)
            xyA_r = np.asarray(AA.obsm["spatial"], dtype=np.float64)
            genes_r = np.asarray(AA.var_names)
            hvg_r = pick_hvg(Axr, a.n_hvg)
            src = "A.h5ad"
        else:
            AA, Axr, xyA_r, genes_r, hvg_r = A, Ax, xyA, genes, hvg
            src = "--input"

        common, ia, ib = np.intersect1d(genes_r, np.asarray(B.var_names),
                                        assume_unique=False, return_indices=True)
        m = np.isin(ia, hvg_r)
        ia, ib = ia[m], ib[m]

        XA = Axr[:, ia]
        XB = lognorm(B.X)[:, ib]
        if sp.issparse(XA):
            XA = XA.toarray()
        if sp.issparse(XB):
            XB = XB.toarray()

        xyB = np.asarray(B.obsm["spatial"], dtype=np.float64)
        M_mean = None
        if a.coord_scale == "match":
            k = min(2000, XA.shape[0], XB.shape[0])
            M_mean = float(np.linalg.norm(XA[:k, None, :] - XB[None, :k, :], axis=2).mean())
        sA, sB, _s = scale_coords(xyA_r, xyB, a.coord_scale, M_mean)

        sliceA = ad.AnnData(XA.astype(np.float32))
        sliceA.obsm["spatial"] = sA.astype(np.float32)
        sliceB = ad.AnnData(XB.astype(np.float32))
        sliceB.obsm["spatial"] = sB.astype(np.float32)

        t = time.time()
        kw = {}
        if a.mass == "check":
            # explicit uniform vs None (both marginals): must match bitwise
            nA, nB = len(XA), B.n_obs
            pi_u = pairwise_align(sliceA, sliceB, alpha=a.alpha, dissimilarity="kl",
                                  a_distribution=np.full(nA, 1.0 / nA),
                                  b_distribution=np.full(nB, 1.0 / nB),
                                  use_gpu=False, verbose=False, progress_bar=False)
            pi = pairwise_align(sliceA, sliceB, alpha=a.alpha, dissimilarity="kl",
                                use_gpu=False, verbose=False, progress_bar=False)
            diff = float(np.abs(np.asarray(pi_u) - np.asarray(pi)).max())
            print(f"{os.path.basename(d):>18s}  CHECK max|pi_explicit_uniform - pi_default| = {diff:.3e}  "
                  f"{'OK' if diff < 1e-6 else 'MISMATCH'}", flush=True)
            continue
        if a.mass == "cells":
            b = B.obs["n_cells"].to_numpy(dtype=np.float64)
            b = b / b.sum()
            kw = dict(a_distribution=np.full(len(XA), 1.0 / len(XA)), b_distribution=b)
        elif a.mass == "counts":
            b = np.asarray(B.X.sum(1)).ravel().astype(np.float64)
            b = b / b.sum()
            kw = dict(a_distribution=np.full(len(XA), 1.0 / len(XA)), b_distribution=b)
        elif a.mass in ("massd", "massg", "massdg"):
            r = nn_median(xyB) / nnA
            if r < 2.0:
                print(f"    r = {r:.2f} < 2 -> uniform mass (no estimate)", flush=True)
            else:
                m, info = est_mass(a.mass, B, xyB, d, medA_counts)
                b = m / m.sum()
                kw = dict(a_distribution=np.full(len(XA), 1.0 / len(XA)), b_distribution=b)
                print(f"    r = {r:.2f}  mass {info['kind']}: min={b.min():.2e} max={b.max():.2e} "
                      f"mean={b.mean():.2e}", flush=True)
        pi = pairwise_align(sliceA, sliceB, alpha=a.alpha, dissimilarity="kl",
                            use_gpu=False, verbose=False, progress_bar=False, **kw)
        pi = np.asarray(pi)
        rs = pi.sum(1, keepdims=True)
        rs[rs == 0] = 1.0
        pred = (pi @ sB) / rs
        if _s != 1.0:
            pred = pred / _s
        np.save(out, pred.astype(np.float64))
        if a.save_pi:
            np.save(os.path.join(out_dir, f"pi_{a.method_name}.npy"), pi.astype(np.float32))
        runtime = time.time() - t_start
        sidecar = dict(method=a.method_name, mass=a.mass, alpha=a.alpha,
                       coord_scale=a.coord_scale, n_hvg=int(a.n_hvg),
                       input=os.path.abspath(a.input), run=run_name,
                       factor=meta.get("factor"), deform=meta.get("deform"),
                       seed=meta.get("seed"), nA=int(len(XA)), nB=int(B.n_obs),
                       scale_factor=float(_s),
                       M_mean=None if M_mean is None else float(M_mean),
                       pi_sum=float(pi.sum()),
                       pi_row_max_over_sum=float((pi.max(1) / np.maximum(pi.sum(1), 1e-12)).mean()),
                       runtime_s=round(runtime, 2),
                       script_sha256_16=script_sha, argv=cmdline,
                       written_at=time.strftime("%Y-%m-%dT%H:%M:%S"))
        with open(os.path.join(out_dir, f"pred_meta_{a.method_name}.json"), "w") as fh:
            json.dump(sidecar, fh, indent=1)
        print(f"{run_name:>18s}  f={meta['factor']} {meta['deform']:>5s} s={meta['seed']}  "
              f"A={len(XA)} B={B.n_obs} src={src} scale={_s:.4f} M_mean={M_mean if M_mean is None else round(M_mean, 3)}  "
              f"pi_sum={pi.sum():.4f}  {time.time() - t:.1f}s", flush=True)


if __name__ == "__main__":
    main()
