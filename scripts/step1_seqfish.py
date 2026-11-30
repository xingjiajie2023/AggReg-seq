"""步骤 1：seqFISH -> data/seqfish_s1.h5ad（原始整数计数，不做任何归一化）"""
import numpy as np
import scipy.sparse as sp
import anndata as ad

SRC = "data/openproblems_seqfish/seqfish_zenodo12785822_raw.h5ad"
DST = "data/seqfish_s1.h5ad"

print("=" * 70)
print("[1] 读入原始文件:", SRC)
a = ad.read_h5ad(SRC)
print("    原始维度:", a.shape)
print("    X 类型:", type(a.X).__name__, "dtype:", a.X.dtype)

# --- 2. 核对整数 ---
d = a.X.data
bad = int(np.sum(d != np.round(d)))
print("[2] X 非整数值个数:", bad, " 值域:", float(d.min()), "-", float(d.max()))
if bad != 0:
    raise SystemExit("X 不是整数，停止")
print("    -> X 全部为整数 ✓")

# --- 3. 剔除 Low quality ---
n0 = a.n_obs
mask_ct = (a.obs["celltype_mapped_refined"].astype(str) != "Low quality").values
print("[3] Low quality 细胞数:", int((~mask_ct).sum()), "（预期约 1645）")
a = a[mask_ct].copy()
print("    剔除后:", a.shape, " 实际剔除:", n0 - a.n_obs)

# --- 4. 重新计算基因数，剔除 <10 ---
ng = np.asarray((a.X > 0).sum(axis=1)).ravel()
mask_ng = ng >= 10
print("[4] 基因数<10 的细胞数:", int((~mask_ng).sum()), "（在步骤3之后重新计算）")
print("    基因数分布: min=%d median=%.0f max=%d" % (ng.min(), np.median(ng), ng.max()))
n1 = a.n_obs
a = a[mask_ng].copy()
print("    再剔除:", n1 - a.n_obs, " 剩余:", a.shape)

# --- 5. float32 CSR + 只保留两列 obs ---
X = sp.csr_matrix(a.X, dtype=np.float32)
print("[5] 新 X:", type(X).__name__, X.dtype, "nnz=", X.nnz)

obs = a.obs[["celltype_mapped_refined", "Area"]].copy()
obs["celltype_mapped_refined"] = obs["celltype_mapped_refined"].astype(str).astype("category")
print("    obs 列:", list(obs.columns), " celltype dtype:", obs["celltype_mapped_refined"].dtype)

out = ad.AnnData(X=X, obs=obs, var=a.var.copy())
out.var_names = a.var_names.copy()
out.obsm["spatial"] = np.asarray(a.obsm["spatial"], dtype=np.float64)

# --- 6. var_names 唯一 ---
print("[6] var_names 唯一:", bool(out.var_names.is_unique), " n=", out.var_names.size)
if not out.var_names.is_unique:
    raise SystemExit("var_names 重复，停止")

out.write_h5ad(DST, compression="gzip")
print("    已写出:", DST)

# --- 7. 核对 ---
b = ad.read_h5ad(DST)
tot = np.asarray(b.X.sum(axis=1)).ravel()
bd = b.X.data
print("=" * 70)
print("[7] 最终维度:", b.shape)
print("    celltype_mapped_refined 各类别细胞数:")
vc = b.obs["celltype_mapped_refined"].value_counts()
for k, v in vc.items():
    print("      %-34s %6d" % (k, v))
print("    类别数:", len(vc))
print("    每细胞计数中位数: %.1f  (min=%.0f max=%.0f)" % (np.median(tot), tot.min(), tot.max()))
print("    X 仍为整数:", bool(np.all(bd == np.round(bd))), " nnz=", b.X.nnz)
print("    X dtype:", b.X.dtype, " obsm:", list(b.obsm.keys()), " spatial:", b.obsm["spatial"].shape)
print("    obs 列:", list(b.obs.columns))
