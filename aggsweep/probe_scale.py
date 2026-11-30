"""Step 0 probe: report the per-run coord-scale coefficient used by the 'match' mode.

Read-only: replicates paste_adapter.py's exact math for one run per factor
(rigid, seed 0) and prints scale s, mean expression distance M_mean, mean A-A
spatial distance Da (raw), and the scaled spatial mean s*Da. Touches nothing.
"""
import numpy as np
import anndata as ad
import scipy.sparse as sp


def lognorm(X):
    X = sp.csr_matrix(X, dtype=np.float32)
    tot = np.asarray(X.sum(1)).ravel()
    tot[tot == 0] = 1.0
    X = sp.diags(1e4 / tot) @ X
    X.data = np.log1p(X.data).astype(np.float32)
    return X.tocsr()


A = ad.read_h5ad("data/seqfish_s1_z2.h5ad")
Ax = lognorm(A.X).toarray()
xyA = np.asarray(A.obsm["spatial"], dtype=np.float64)
print(f"A = {A.shape} (from --input data/seqfish_s1_z2.h5ad)")

Da = float(np.linalg.norm(xyA[:2000][:, None] - xyA[:2000][None, :], axis=2).mean())
print(f"A-A mean spatial distance (raw, first 2000 pts): Da = {Da:.4f}\n")

for f in ["f1_rigid_s0", "f2_rigid_s0", "f4_rigid_s0", "f8_rigid_s0"]:
    B = ad.read_h5ad(f"runs/seqfish_z2/{f}/B.h5ad")
    XB = lognorm(B.X).toarray()
    k = min(2000, Ax.shape[0], XB.shape[0])
    M_mean = float(np.linalg.norm(Ax[:k, None, :] - XB[None, :k, :], axis=2).mean())
    s = float(np.sqrt(M_mean / Da))
    xyB = np.asarray(B.obsm["spatial"], dtype=np.float64)
    Db_raw = float(np.linalg.norm(
        np.vstack([xyA, xyB])[:2000][:, None] - np.vstack([xyA, xyB])[:2000][None, :], axis=2).mean())
    print(f"{f:>14s}  spots={B.n_obs:>6d}  s={s:.4f}  M_mean={M_mean:9.3f}  "
          f"s*Da={s * Da:9.3f}  M/(s*Da)={M_mean / (s * Da):.2f}")
