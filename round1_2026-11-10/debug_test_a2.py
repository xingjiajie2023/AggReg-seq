import numpy as np, faiss, torch

z = np.load("preds/round1_2026-11-10/seqfish_z2/f8_rigid_s0/embd_cache.npz")
eA, eB = z["eA"], z["eB"]
print("nan in eA:", int(np.isnan(eA).sum()), "nan in eB:", int(np.isnan(eB).sum()))
nB = np.linalg.norm(eB, axis=1)
print("eB norms: min", np.nanmin(nB), "max", np.nanmax(nB),
      "nan norms:", int(np.isnan(nB).sum()), "zero norms:", int((nB == 0).sum()))
bad = np.where(~np.isfinite(nB) | (nB == 0))[0]
print("bad eB rows:", bad[:10])
badA = np.where(~np.isfinite(np.linalg.norm(eA, axis=1)))[0]
print("bad eA rows:", badA[:10], "count", len(badA))

def simmat(A, B):
    a = A.copy().astype("float32"); b = B.copy().astype("float32")
    faiss.normalize_L2(a); faiss.normalize_L2(b)
    idx = faiss.index_factory(b.shape[1], "Flat", faiss.METRIC_INNER_PRODUCT)
    idx.add(b)
    s, o = idx.search(a, b.shape[0])
    return s, o

s_full, _ = simmat(eA, eB)
print("sim_full nan count:", int((~np.isfinite(s_full)).sum()),
      "col0 nan:", int((~np.isfinite(s_full[:, 0])).sum()))
s20, o20 = simmat(eA, eB)  # same; compare k=20 style below
a = eA.copy().astype("float32"); b = eB.copy().astype("float32")
faiss.normalize_L2(a); faiss.normalize_L2(b)
idx = faiss.index_factory(b.shape[1], "Flat", faiss.METRIC_INNER_PRODUCT)
idx.add(b)
s20, o20 = idx.search(a, 20)
ours = np.where(np.isfinite(s_full), s_full, -np.inf).argmax(1)
print("mismatch vs official-style k=20 top1:", int((o20[:, 0] != ours).sum()))
