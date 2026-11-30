#!/usr/bin/env python
"""SLAT adapter -> pred_slat_*.npy, drop-in for evaluate.py.

Contract (same as paste_adapter): pred[i] = where A cell i lands in B's frame.
SLAT produces a *matching* (A cell -> B spot), not a coordinate transform, so
pred[i] = b_xy[matched B spot].  This is the method's own output resolution and
is directly comparable with PASTE's spot-centre predictions.

Pipeline (official tutorial order, no parameter tuning):
  Cal_Spatial_Net(A/B, k_cutoff=10, model='KNN')
  edges, features = load_anndatas([A, B], feature='DPCA')
  embd0, embd1, _ = run_SLAT(features, edges)
  best, index, dist = spatial_match([embd0, embd1], adatas=[A, B], reorder=False)

SLAT has no mass argument; only the uniform setting applies.

Usage:
  python aggsweep/slat_adapter.py --runs runs/seqfish_z2 --input data/seqfish_s1_z2.h5ad \
      --pred-dir preds/2026-11-09/seqfish_z2 --method-name slat_U
"""
import argparse
import glob
import hashlib
import json
import os
import sys
import time

import anndata as ad
import numpy as np
import scipy.sparse as sp
import torch

from scSLAT.model import Cal_Spatial_Net, load_anndatas, run_SLAT, spatial_match


def raw_counts(X):
    X = sp.csr_matrix(X, dtype=np.float32)
    return X


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--runs", required=True)
    p.add_argument("--input", required=True)
    p.add_argument("--pred-dir", required=True)
    p.add_argument("--method-name", default="slat_U")
    p.add_argument("--only", nargs="*")
    p.add_argument("--force", action="store_true")
    p.add_argument("--seed", type=int, default=0, help="torch/numpy seed for SLAT training")
    p.add_argument("--smooth", dest="smooth", action="store_true", default=True,
                   help="official coordinate smoothing in spatial_match (default on)")
    p.add_argument("--no-smooth", dest="smooth", action="store_false",
                   help="sensitivity variant: cosine top-1 without coordinate smoothing")
    a = p.parse_args()

    script_sha = hashlib.sha256(open(os.path.abspath(__file__), "rb").read()).hexdigest()[:16]
    cmdline = " ".join(sys.argv)

    A0 = ad.read_h5ad(a.input)
    dirs = sorted(os.path.dirname(f) for f in glob.glob(os.path.join(a.runs, "*", "truth.npz")))
    if a.only:
        dirs = [d for d in dirs if os.path.basename(d) in set(a.only)]
    if not dirs:
        raise SystemExit("no run dirs")

    for d in dirs:
        run_name = os.path.basename(d)
        out_dir = os.path.join(a.pred_dir, run_name)
        os.makedirs(out_dir, exist_ok=True)
        out = os.path.join(out_dir, f"pred_{a.method_name}.npy")
        if os.path.exists(out) and not a.force:
            print(f"skip {run_name} (exists)")
            continue
        t_start = time.time()
        B0 = ad.read_h5ad(os.path.join(d, "B.h5ad"))
        meta = json.load(open(os.path.join(d, "meta.json")))

        # same-res control: A is the aggregated slice inside the run dir
        a_path = os.path.join(d, "A.h5ad")
        src = "A.h5ad" if os.path.exists(a_path) else "--input"
        AA = ad.read_h5ad(a_path) if os.path.exists(a_path) else A0

        common, ia, ib = np.intersect1d(np.asarray(AA.var_names), np.asarray(B0.var_names),
                                        assume_unique=False, return_indices=True)
        A = ad.AnnData(X=raw_counts(AA.X)[:, ia])
        A.var_names = common
        A.obsm["spatial"] = np.asarray(AA.obsm["spatial"], dtype=np.float64)
        B = ad.AnnData(X=raw_counts(B0.X)[:, ib])
        B.var_names = common
        B.obsm["spatial"] = np.asarray(B0.obsm["spatial"], dtype=np.float64)

        np.random.seed(a.seed)
        torch.manual_seed(a.seed)
        Cal_Spatial_Net(A, k_cutoff=10, model="KNN")
        Cal_Spatial_Net(B, k_cutoff=10, model="KNN")
        edges, features = load_anndatas([A, B], feature="DPCA", check_order=False)
        embd0, embd1, _t = run_SLAT(features, edges)

        # Official spatial_match: L2-normalised cosine top-k, then (if smooth) pick the
        # candidate closest in [0,1]-scaled coordinates.  Arguments are swapped so the
        # query is A and the source is B, i.e. we get a dense A->B mapping
        # (the tutorial's order yields only B->A, one A cell per B spot).
        best, index, dist = spatial_match([embd1, embd0], adatas=[B, A],
                                          reorder=False, smooth=a.smooth)
        best = np.asarray(best).astype(int)
        nA, nB = A.n_obs, B.n_obs
        if len(best) != nA:
            raise SystemExit(f"unexpected match length {len(best)} != nA {nA}")
        orient = "A->B (query=A, source=B)"
        n_official = int(len(np.unique(best)))

        bxy = np.asarray(B.obsm["spatial"], dtype=np.float64)
        pred = bxy[best]
        np.save(out, pred.astype(np.float64))

        sidecar = dict(method=a.method_name, mass="uniform (SLAT has no mass argument)",
                       alpha=None, coord_scale="n/a", n_hvg=None,
                       input=os.path.abspath(a.input), run=run_name, src=src,
                       factor=meta.get("factor"), deform=meta.get("deform"),
                       seed=meta.get("seed"), slat_seed=a.seed,
                       nA=int(nA), nB=int(nB), orient=orient,
                       assign="official spatial_match (cosine top-20, smooth=%s)" % a.smooth,
                       n_unique_spots_used=n_official,
                       runtime_s=round(time.time() - t_start, 2),
                       script_sha256_16=script_sha, argv=cmdline,
                       written_at=time.strftime("%Y-%m-%dT%H:%M:%S"))
        with open(os.path.join(out_dir, f"pred_meta_{a.method_name}.json"), "w") as fh:
            json.dump(sidecar, fh, indent=1)
        print(f"{run_name:>18s}  f={meta['factor']} {meta['deform']:>5s} s={meta['seed']}  "
              f"A={nA} B={nB} src={src} smooth={a.smooth} spots_used={n_official}  "
              f"{time.time() - t_start:.1f}s", flush=True)


if __name__ == "__main__":
    main()
