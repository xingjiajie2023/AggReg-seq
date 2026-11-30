"""Verify pred shapes and report paste_same scale lines. Read-only."""
import glob
import numpy as np

bad = 0
files = glob.glob("runs/seqfish_z2_same/*/pred_paste.npy")
for f in files:
    d = f.rsplit("/", 1)[0]
    T = np.load(d + "/truth.npz")
    pr = np.load(f)
    if pr.shape != T["a_xy"].shape:
        print("BAD", d, pr.shape, T["a_xy"].shape)
        bad += 1
print("same-res pred_paste: bad =", bad, " total =", len(files))

for m in ["a0", "a05"]:
    fs = glob.glob(f"runs/seqfish_z2/*/pred_paste_{m}.npy")
    ok = sum(np.load(f).shape == np.load(f.rsplit("/", 1)[0] + "/truth.npz")["a_xy"].shape for f in fs)
    print(m, "ok:", ok, "/", len(fs))

for m in ["paste_mass", "paste_massc", "paste_massd", "paste_massg", "paste_massdg"]:
    fs = glob.glob(f"runs/seqfish_z2/*/pred_{m}.npy")
    ok = sum(np.load(f).shape == np.load(f.rsplit("/", 1)[0] + "/truth.npz")["a_xy"].shape for f in fs)
    print(m, "ok:", ok, "/", len(fs))
