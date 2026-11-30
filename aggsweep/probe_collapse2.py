"""Probe 2: same as probe_collapse but with cg's inner emd numItermaxEmd=1e7.

If the network simplex simply needs more iterations, pi should stop being the
uniform init and the loss should decrease below the G0 loss (14028.18).
"""
import os
import sys
import time

import numpy as np
import anndata as ad
import scipy.sparse as sp

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ot.optim  # noqa: E402
from paste_compat import patch_paste  # noqa: E402

_orig_cg = ot.optim.cg


def cg_big(*a, **k):
    k["numItermaxEmd"] = 10_000_000
    return _orig_cg(*a, **k)


ot.optim.cg = cg_big
patch_paste()
from paste import pairwise_align  # noqa: E402

RUN = "runs/mosta_crop/f8_rigid_s0"
A = ad.read_h5ad("data/mosta_e165_crop.h5ad")
B = ad.read_h5ad(os.path.join(RUN, "B.h5ad"))


def lognorm(X):
    X = sp.csr_matrix(X, dtype=np.float32)
    tot = np.asarray(X.sum(1)).ravel()
    tot[tot == 0] = 1.0
    X = sp.diags(1e4 / tot) @ X
    X.data = np.log1p(X.data).astype(np.float32)
    return X.tocsr()


def pick_hvg(X, n):
    mean = np.asarray(X.mean(0)).ravel()
    sq = np.asarray(X.multiply(X).mean(0)).ravel()
    var = sq - mean ** 2
    var[mean < 0.01] = -np.inf
    return np.sort(np.argsort(-var)[:n])


Ax = lognorm(A.X)
hvg = pick_hvg(Ax, 2000)
common, ia, ib = np.intersect1d(np.asarray(A.var_names), np.asarray(B.var_names),
                                return_indices=True)
m = np.isin(ia, hvg)
ia, ib = ia[m], ib[m]
XA = np.asarray(Ax[:, ia].todense(), dtype=np.float32)
XB = np.asarray(lognorm(B.X)[:, ib].todense(), dtype=np.float32)

xyA = np.asarray(A.obsm["spatial"], dtype=np.float64)
xyB = np.asarray(B.obsm["spatial"], dtype=np.float64)
k = 2000
M_mean = float(np.linalg.norm(XA[:k, None, :] - XB[None, :k, :], axis=2).mean())
Da = np.linalg.norm(xyA[:k][:, None] - xyA[:k][None, :], axis=2).mean()
s = np.sqrt(M_mean / Da)
print(f"M_mean={M_mean:.3f} s={s:.4f}", flush=True)

sA = ad.AnnData(XA)
sA.obsm["spatial"] = (xyA * s).astype(np.float32)
sB = ad.AnnData(XB)
sB.obsm["spatial"] = (xyB * s).astype(np.float32)

t = time.time()
pi, obj = pairwise_align(sA, sB, alpha=0.1, dissimilarity="kl",
                         use_gpu=False, verbose=True, progress_bar=False,
                         return_obj=True)
pi = np.asarray(pi)
print(f"elapsed {time.time()-t:.1f}s  obj {obj}", flush=True)
rs = pi.sum(1)
print("row max/row sum mean %.4f" % (pi.max(1) / np.maximum(rs, 1e-12)).mean(), flush=True)
print("pi min %.3e max %.3e" % (pi.min(), pi.max()), flush=True)
pred = (pi @ (xyB * s)) / np.maximum(rs[:, None], 1e-12) / s
print("pred_std", np.round(pred.std(0), 2), "B_std", np.round(xyB.std(0), 2), flush=True)
T = np.load(os.path.join(RUN, "truth.npz"))
err = np.linalg.norm(pred - T["gt"], axis=1) / float(T["diag"])
print("nTRE_med %.4f" % np.median(err), flush=True)
np.save(os.path.join(RUN, "pred_paste_emdfix.npy"), pred)
