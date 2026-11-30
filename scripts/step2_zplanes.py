"""步骤 2：seqFISH z 面核对（只读分析 + 额外输出 z2/z5 子集，不改动 s1）"""
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
import anndata as ad

SRC = "data/seqfish_s1.h5ad"
a = ad.read_h5ad(SRC)
S = np.asarray(a.obsm["spatial"], dtype=np.float64)
names = pd.Series(a.obs_names)

parts = names.str.extract(r"(embryo\d+)_(Pos\d+)_cell(\d+)_z(\d+)")
parts.columns = ["embryo", "pos", "cell", "z"]
if parts.isna().any().any():
    raise SystemExit("obs_names 解析失败，停止：%s" % parts.isna().sum().to_dict())

z = parts["z"].values
pos = parts["pos"].values
print("=" * 70)
print("[1] 细胞数: z2 =", int((z == "2").sum()), " z5 =", int((z == "5").sum()),
      " 合计 =", len(z), " (文件 n_obs=%d)" % a.n_obs)
print("    胚胎:", parts.embryo.unique(), " pos 数:", len(np.unique(pos)))


def nn_median(P, label):
    t = cKDTree(P)
    d, _ = t.query(P, k=2)
    md = float(np.median(d[:, 1]))
    print("    %-22s n=%6d  最近邻中位数=%.5f  均值=%.5f" % (label, len(P), md, float(d[:, 1].mean())))
    return md


print("[2] 最近邻距离 (cKDTree, k=2):")
md_all = nn_median(S, "z2+z5 合并")
md_z2 = nn_median(S[z == "2"], "仅 z2")
md_z5 = nn_median(S[z == "5"], "仅 z5")
ratio = md_all / min(md_z2, md_z5)
print("    合并/单独 比值 = %.3f  (阈值 <0.8 视为叠在一起)" % ratio)

print("[3] 每个 pos 的 z2/z5 包围盒重叠比例:")
rows = []
for p in sorted(np.unique(pos), key=lambda s: int(s.replace("Pos", ""))):
    m2 = (pos == p) & (z == "2")
    m5 = (pos == p) & (z == "5")
    if m2.sum() == 0 or m5.sum() == 0:
        rows.append((p, int(m2.sum()), int(m5.sum()), np.nan, np.nan, np.nan))
        continue
    P2, P5 = S[m2], S[m5]
    b2 = (P2[:, 0].min(), P2[:, 0].max(), P2[:, 1].min(), P2[:, 1].max())
    b5 = (P5[:, 0].min(), P5[:, 0].max(), P5[:, 1].min(), P5[:, 1].max())
    ox = min(b2[1], b5[1]) - max(b2[0], b5[0])
    oy = min(b2[3], b5[3]) - max(b2[2], b5[2])
    inter = max(0.0, ox) * max(0.0, oy)
    ar2 = (b2[1] - b2[0]) * (b2[3] - b2[2])
    ar5 = (b5[1] - b5[0]) * (b5[3] - b5[2])
    rows.append((p, int(m2.sum()), int(m5.sum()), ar2, ar5, inter / min(ar2, ar5)))

df = pd.DataFrame(rows, columns=["pos", "n_z2", "n_z5", "area_z2", "area_z5", "overlap_ratio"])
print(df.to_string(index=False, float_format=lambda x: "%.3f" % x))
ov = df["overlap_ratio"].dropna()
print("    重叠比例: 均值=%.3f 最小=%.3f 最大=%.3f  超过0.5的pos数=%d/%d"
      % (ov.mean(), ov.min(), ov.max(), int((ov > 0.5).sum()), len(ov)))

print("[4] 判断:")
cond1 = ratio < 0.8
cond2 = (ov > 0.5).mean() > 0.5
print("    条件1 合并最近邻 < 0.8×单独值:", cond1, "(%.3f)" % ratio)
print("    条件2 包围盒重叠>0.5 的 pos 占多数:", cond2, "(%.1f%%)" % (100 * (ov > 0.5).mean()))
print("    =>", "两个 z 面在 xy 上叠在一起，建议只取一个 z 面" if (cond1 or cond2) else "两个 z 面在 xy 上未明显重叠")

print("[5] 写 z2 / z5 子集:")
for zz, dst in [("2", "data/seqfish_s1_z2.h5ad"), ("5", "data/seqfish_s1_z5.h5ad")]:
    sub = a[(z == zz)].copy()
    sub.write_h5ad(dst, compression="gzip")
    r = ad.read_h5ad(dst)
    tot = np.asarray(r.X.sum(1)).ravel()
    print("    %s  n=%d  shape=%s  计数中位数=%.0f  整数=%s"
          % (dst, r.n_obs, r.shape, np.median(tot), bool(np.all(r.X.data == np.round(r.X.data)))))
