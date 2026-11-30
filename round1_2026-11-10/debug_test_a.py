import json
import numpy as np
import torch
import faiss

d = "preds/round1_2026-11-10/seqfish_z2/f8_rigid_s0"
z = np.load(d + "/embd_cache.npz")
eA, eB = z["eA"], z["eB"]
print("eA", eA.shape, eA.dtype, "eB", eB.shape, eB.dtype)

# path 1: official call exactly as round1 script did
from scSLAT.model import spatial_match
best_off, order, sim = spatial_match([torch.tensor(eB), torch.tensor(eA)],
                                     adatas=[None, None], reorder=False, smooth=False)
best_off = np.asarray(best_off)
print("official best:", best_off.shape, best_off[:10])

# path 2: wrapper
def official_cosine_matrix(embdA, embdB):
    a = embdA.copy().astype("float32"); b = embdB.copy().astype("float32")
    faiss.normalize_L2(a); faiss.normalize_L2(b)
    index = faiss.index_factory(b.shape[1], "Flat", faiss.METRIC_INNER_PRODUCT)
    index.add(b)
    sim, order = index.search(a, b.shape[0])
    return sim

sim_full = official_cosine_matrix(eA, eB)
ours = sim_full.argmax(1)
print("ours:", ours.shape, ours[:10])
print("mismatch:", int((best_off != ours).sum()), "/", len(ours))
# where do they differ, what are the sims?
diff = np.where(best_off != ours)[0]
if len(diff):
    i = diff[0]
    print("first diff i=", i, "official=", best_off[i], "ours=", ours[i],
          "sim_off_top5=", sim[i, :5], "sim_full_top5=", np.sort(sim_full[i])[::-1][:5])
