# aggsweep: 聚合倍数动机实验（CPU）

依赖：`numpy scipy pandas anndata`（anndata 0.13 下测过）。三个脚本：

| 脚本 | 作用 |
|---|---|
| `simulate.py` | 由一张单细胞分辨率切片生成切片对：A=原细胞，B=方形分块聚合（计数求和）+ 已知形变 |
| `baseline_icp.py` | 仅坐标的刚性 ICP（地板参考，不看表达） |
| `evaluate.py` | 对每个 run 里的 `pred_<方法>.npy` 打分，汇总均值/标准差 |

## 运行

```bash
python simulate.py --input data/seqfish_s1_z2.h5ad --out runs/seqfish_z2 \
    --n-cells 10128 --label-key celltype_mapped_refined \
    --factors 1 2 4 8 --deforms rigid mild --seeds 0 1 2
python baseline_icp.py --runs runs/seqfish_z2
python evaluate.py --runs runs/seqfish_z2 --min-label-count 100
```

先小样验证：`--factors 8 --deforms rigid --seeds 0`。

## 设计

- 输入 X 必须是原始整数计数（否则报错）。`--n-cells` 小于总数时做**空间裁剪**（取离中心最近的细胞），不做随机抽样，密度不变。`0` 表示全部。
- 基础间距 = 最近邻距离中位数；聚合块边长 = 倍数 × 基础间距；网格偏移随种子随机，所以 A 与 B 的网格不对齐。倍数 1 时每个 spot 仍平均约 1.1 个细胞。
- spot 坐标取块中心（规则格点，更像 Visium）。每个 spot 的标签是块内多数标签。
- 形变：`rigid` = 旋转 ±20° + 平移 ±5% 边长；`mild` = rigid + 平滑正弦位移（幅度 3% 边长）。
- 可选 `--thin 0.7`：对 B 的计数做二项稀释，模拟捕获效率差异。

## 输出结构

`<out>/f{倍数}_{形变}_s{种子}/` 下：`B.h5ad`（spot×基因，X 为求和计数，`obsm['spatial']` 已形变，`obs['n_cells']`、`obs['label']`）、`truth.npz`、`meta.json`；`<out>/manifest.csv` 列出所有 run。
A 不复制，路径在 `meta.json` 的 `input`。每个 run 的 B 都会写一份，MOSTA crop 约几十 MB 每个，24 个 run 注意磁盘。

## 其他方法怎么接入

每个方法为每个 run 写 `pred_<方法名>.npy`，形状 `(n_cells, 2)`：**A 的每个细胞（行顺序同输入 h5ad / `truth.npz` 的 `a_xy`）在 B 坐标系里的预测位置**。
PASTE/SLAT 这类输出传输矩阵 π（A×B）的方法：`pred_i = Σ_j π_ij · b_xy_j / Σ_j π_ij`。`evaluate.py` 自动发现所有 `pred_*.npy`。

## 指标

| 指标 | 含义 |
|---|---|
| `nTRE` | 平均误差 / A 的包围盒对角线 |
| `TRE_tile` | 平均误差 / spot 边长 |
| `PCK1` | 误差 < 1 个 spot 边长的比例 |
| `hit1` | 预测位置最近的 B spot 恰好是真值 spot |
| `label_acc` | 该 spot 的多数标签 = A 细胞标签；只统计细胞数 ≥ `--min-label-count` 的类别，被排除的类别在末尾列出 |

内置两行参考：`ceiling`（直接用真值 spot 中心，反映量化误差和标签纯度的上限）、`identity`（不做任何对齐的下限）。

## 已知局限

- A、B 来自同一张切片，表达上没有技术差异，测的是“聚合本身”造成的退化（方法的上限）。
- ICP 只看坐标，对近似对称的组织形状会选错旋转；它是地板，不是竞争基线。
- 合成数据自测（均匀方形）里 ICP 在高倍数下失败，部分原因就是方形的 90° 对称，真实组织通常没有这个问题。
