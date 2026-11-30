import numpy as np, faiss

z = np.load("preds/round1_2026-11-10/seqfish_z2/f8_rigid_s0/embd_cache.npz")
eA, eB = z["eA"], z["eB"]
a = eA.copy().astype("float32"); b = eB.copy().astype("float32")
faiss.normalize_L2(a); faiss.normalize_L2(b)
idx = faiss.index_factory(b.shape[1], "Flat", faiss.METRIC_INNER_PRODUCT)
idx.add(b)

s, o = idx.search(a, 393)
print("shapes:", s.shape, o.shape)
print("row0 o[:6]:", o[0, :6])
print("row0 s[:6]:", s[0, :6])
print("row0 s sorted desc [:6]:", np.sort(s[0])[::-1][:6])
print("row0 s max:", s[0].max(), "at col:", int(s[0].argmax()))
print("is s descending along row?", bool(np.all(np.diff(s[0]) <= 1e-6)))
print("is s descending along col0?", bool(np.all(np.diff(s[:, 0]) <= 1e-6)))
diff = np.where(o[:, 0] != s.argmax(1))[0]
print("n_diff:", len(diff), "first:", diff[:5])
i = diff[0]
print(f"row {i}: o[0,0]={o[i,0]} s={s[i,0]} | argmax={s[i].argmax()} s_there={s[i].max()}")
# check a pure-numpy exact computation as ground truth
gn = a / np.linalg.norm(a, axis=1, keepdims=True)
bn = b / np.linalg.norm(b, axis=1, keepdims=True)
S = (gn @ bn.T).astype(np.float32)
print("numpy argmax row0:", int(S[0].argmax()), "numpy max row0:", float(S[0].max()))
print("numpy vs faiss o[:,0] mismatch:", int((S.argmax(1) != o[:, 0]).sum()))
print("numpy vs faiss argmax mismatch:", int((S.argmax(1) != s.argmax(1)).sum()))
