import numpy as np, faiss

z = np.load("preds/round1_2026-11-10/seqfish_z2/f8_rigid_s0/embd_cache.npz")
eA, eB = z["eA"], z["eB"]
a = eA.copy().astype("float32"); b = eB.copy().astype("float32")
faiss.normalize_L2(a); faiss.normalize_L2(b)
idx = faiss.index_factory(b.shape[1], "Flat", faiss.METRIC_INNER_PRODUCT)
idx.add(b)

def top1(k):
    s, o = idx.search(a, k)
    # argmax over returned sims vs faiss order[:,0]
    am = np.where(np.isfinite(s), s, -np.inf).argmax(1)
    return o[:, 0], am, s

o20, am20, s20 = top1(20)
o100, am100, _ = top1(100)
o393, am393, s393 = top1(393)
o392, am392, _ = top1(392)
print("order top1 agree: 20vs100", int((o20 == o100).sum()),
      "20vs393", int((o20 == o393).sum()), "20vs392", int((o20 == o392).sum()))
print("argmax agree: 20vs393", int((am20 == am393).sum()),
      "order-vs-argmax@20", int((o20 == am20).sum()),
      "order-vs-argmax@393", int((o393 == am393).sum()))
print("row0 k20 top3:", o20[0, :3], s20[0, :3])
print("row0 k393 sorted top3 cols:", np.argsort(-np.where(np.isfinite(s393[0]), s393[0], -np.inf))[:3],
      "sims:", np.sort(s393[0])[::-1][:3])
print("s393[0, [0,187,296]]:", s393[0][[0, 187, 296]])
print("s393 row0 max:", np.nanmax(s393[0]), "argmax:", int(np.nanargmax(s393[0])))
