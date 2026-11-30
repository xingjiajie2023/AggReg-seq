# 8 篇基线对比 · 阶段 A 只读核查笔记

日期：2026-11-12
协议：`C:/Users/Lenovo/Downloads/AggReg_8_Baselines_and_Code.txt`
工程：本地 `agg_consistent_reg/` ⇄ 服务器 `~/xjj/agg_consistent_reg/`
**本阶段未修改我们的模型、未安装任何包、未运行任何基线方法、未读取 truth 值用于建模。**

---

## 1. 用户补充指令的执行结果

> 「服务器上 xing-v26 应该有一部分代码，没有的话你再下载」

**已定位并核实**：服务器 `~/xjj/Xing-v26/`（注意大小写）存在，且确实含大量基线资产。
本轮按"先复用、缺的再下载"执行；下载与上传状态见 §7。

⚠️ **重要口径更正**：`Xing-v26` 属于 **DOTS / SpaPath 项目**，其既有结果表
`method_results_verified.csv` 的任务是 **Broad 36 / Stress 117 / DLPFC 6 对切片**，
评价指标是 TRE（按模板点间距归一化）、PCK@1 spacing、DLPFC 标签一致性。
**这与本轮要求的 `shift_val` 12 对"细胞→聚合 spot"任务不是同一套数据、不是同一真值定义、不是同一归一化尺度。**
因此其**结果数值一律不可复用/不可混入主表**；可复用的只有**作者源码、适配器经验、独立环境**。

---

## 2. 数据契约实测（附件第 1 条，逐项核对）

实测脚本：`baselines/stage_a_contract.py` → `baselines/stage_a_contract.json`（服务器实跑）。
核查对象：`outputs/manifests_shift_v0/shift_val.jsonl` 全部 12 对。

### 2.1 每个 pair 目录的真实文件

```
observation.npz   source_counts.npz   fine_counts.npz   coarse_counts.npz
supervision.npz   meta.json
```

`observation.npz` 字段（**全部为可观测量**）：

| 字段 | shape | 含义 |
| --- | --- | --- |
| `source_xy` | `[N,2]` float64 | **A：源细胞坐标** |
| `source_ids` | `[N]` | 源细胞 ID |
| `fine_xy` | `[M,2]` float64 | **B：细 spot 中心坐标** |
| `fine_halfwidth` | `[M,2]` | 细 spot 半宽（常量） |
| `coarse_xy` / `coarse_halfwidth` / `parent` | `[Mc,2]` / `[Mc,2]` / `[M]` | 粗视图与 parent 映射 |
| `gene_ids` | `[351]` | 基因顺序 |
| `coord_frame` / `coord_unit` / `normalization` / `observation_relation` | 标量 | 坐标框架、单位、归一化语义、观测关系 |

计数矩阵为 **scipy CSR 稀疏 npz**（字段 `data/indices/indptr/format/shape`）：
`source_counts [N,351]`、`fine_counts [M,351]`、`coarse_counts [Mc,351]`，为**原始可加整数计数**，基因顺序一致，无捕获效率/背景项（P5 阶段 A 已实测 `eta=1, beta=0`）。

`supervision.npz` 字段（**仅登记字段名与 shape，本轮不读取其值用于任何输入/初始化/选参**）：
`gt [N,2]`、`spot_of_cell_fine [N]`、`n_cells_fine [M]`、`n_cells_coarse [Mc]`、`labels_source [N]`。
这些是**真值**，按附件第 93 条**不得输入任何 baseline 或我们的模型**；只在最终统一评估时作为标签使用。

### 2.2 逐对尺度（实测，来自 `meta.json`）

| pair_id | N | M_fine | M_coarse | f_fine 标签 | 每 spot 实际细胞数均值 | 空 tile 比例 | diag | deform |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| shift_n1024_f4-8_k0_p0001 | 1024 | 153 | 54 | 4 | 6.69 | 0.70 | 8.612 | rigid |
| shift_n1024_f8-16_k0_p0002 | 1024 | 49 | 21 | 8 | 20.90 | 0.66 | 8.612 | rigid |
| shift_n1024_f4-8_k1_p0003 | 1024 | 144 | 46 | 4 | 7.11 | 0.31 | 8.612 | rigid |
| shift_n1024_f8-16_k1_p0004 | 1024 | 44 | 20 | 8 | 23.27 | 0.37 | 8.612 | rigid |
| shift_n512_f4-8_k0_p0005 | 512 | 104 | 42 | 4 | 4.92 | 0.56 | 8.612 | rigid |
| shift_n512_f8-16_k0_p0006 | 512 | 35 | 14 | 8 | 14.63 | 0.51 | 8.612 | rigid |
| shift_n512_f4-8_k1_p0007 | 512 | 105 | 45 | 4 | 4.88 | 0.49 | 8.612 | rigid |
| shift_n512_f8-16_k1_p0008 | 512 | 42 | 17 | 8 | 12.19 | 0.35 | 8.612 | rigid |
| shift_n256_f4-8_k0_p0009 | 256 | 56 | 23 | 4 | 4.57 | 0.65 | 8.612 | rigid |
| shift_n256_f8-16_k0_p0010 | 256 | 22 | 9 | 8 | 11.64 | 0.39 | 8.612 | rigid |
| shift_n256_f4-8_k1_p0011 | 256 | 44 | 17 | 4 | 5.82 | 0.39 | 8.612 | rigid |
| shift_n256_f8-16_k1_p0012 | 256 | 17 | 6 | 8 | 15.06 | 0.15 | 8.612 | rigid |

### 2.3 附件第 1 条的两个警告都已实测成立

- **N ≠ M，且 M ≪ N**：N∈{256,512,1024}，M_fine∈[17,153]。任何假定 N=M 或一对一 Hungarian 的入口都必须改（附件第 46 条对 SLAT 也专门提醒了"允许多对一"）。
- **`f_fine` 标签 ≠ 每 spot 细胞数**：`f_fine=4` 时实际均值 4.57–7.11，`f_fine=8` 时 11.64–23.27，且 `cells_per_spot_fine.cv` 可达 0.598。**不得用 f 标签推算容量或成员数。**
- **无 `mask` 字段**：`empty_tile_ratio_fine` 0.15–0.70 说明大量 spot 计数全零，但 `fine_counts` 的 M 包含全部 tile。适配器里对空 spot 的判定必须**仅用可观测计数**（例如 `fine_counts` 行和为零），**不得用 `n_cells_fine`**。
- `observation_relation = shared_cells_sum`，即 B 是 A 的同批源细胞计数求和（`Y = R^T X`），`pitch = 0.03365`，`tile_fine = 0.13459`。坐标单位与归一化尺度由 `meta.diag = 8.61193` 给出。

---

## 3. 评估口径（附件第 95 条：统一真值定义与归一化尺度）

**直接复用现有实现，不新造口径**（`eval_p3.py` L20–24）：

```python
def ntre(xy, gt, D):
    err = np.linalg.norm(xy - gt, axis=1) / D      # D = meta["diag"] = 8.6119
    return {"ntre_mean": err.mean(), "ntre_med": np.median(err),
            "p90": np.quantile(err, 0.9), "pck_0.01": (err < 0.01).mean()}
```

- warp nTRE / median / p90 / PCK@1% 用 `gt [N,2]` 与 `D=meta["diag"]`。
- 对应准确率：`(plan.argmax(1) == spot_of_cell_fine).mean()`，仅对**有合法对应输出**的方法计算。
- 计划相关指标仅对**有软计划输出**的方法计算；缺失一律记 `NA`，**不从 truth 补计划，不把最近邻派生匹配冒称原生计划**（附件第 95 条）。
- 统一方向 **A→B**，输出恢复到 `coord_unit` 物理单位；嵌入类输出不算完成配准（附件第 94 条）。

---

## 4. 服务器环境与方法资产盘点（附件第 2 条）

探测脚本：`baselines/stage_a_methods.py` → `baselines/stage_a_methods.json`（服务器实跑）。

### 4.1 环境

| 环境 | Python | 关键包 | 用途 |
| --- | --- | --- | --- |
| `aggsweep_work/venv` | 3.12.9 | torch, **paste**, torch_geometric | AggReg 主环境（scipy/torch 2.7.1） |
| `aggsweep_work/env_slat` | 3.11.18 | torch, scanpy, **scSLAT**, torch_geometric | SLAT 独立环境 |
| `miniconda3/envs/spapath` | 3.10.21 | torch, scanpy, torch_geometric | v26 / GPSA / STalign 适配候选 |
| `miniconda3/envs/spasda` | 3.10.21 | torch | SpaSDA |
| `miniconda3/envs/stagate` | 3.8.15 | scanpy | STAGATE |
| `miniconda3/envs/jwd`, `base` | 3.12.7 / 3.12.9 | torch(, torch_geometric) | 备用 |

GPU：4 × Tesla P100-PCIE-16GB（探测时空闲）；磁盘余量 51T。
**新依赖一律走独立环境，不污染 AggReg 环境**（附件第 2 条）。

### 4.2 网络（决定"缺的能不能下载"）

| 通道 | 实测 |
| --- | --- |
| 服务器 → GitHub `git ls-remote` | **超时 / 502（连不通）** |
| 服务器 → 清华 PyPI 镜像 | HTTP 200，`pip config` 已指向 `https://pypi.tuna.tsinghua.edu.cn/simple` |
| 本地 → GitHub | 可用（`git ls-remote` 成功，curl 200） |

**结论**：服务器可 `pip install`（走镜像），但**不能 `git clone`**；缺的仓库必须**本地下载 → 打包上传**（已按此执行，见 §7）。

### 4.3 已有作者源码及 commit（服务器）

| 方法 | 路径（相对 `~/xjj/`） | commit / 来源记录 |
| --- | --- | --- |
| 3d-OT | `Xing-v26/3d-OT-main/`（`lib_3d_OT`, `Benchmarking`） | **无 commit 记录**，快照；需以文件哈希标识 |
| SLAT | `Xing-v26/experiments/baseline_extension_pre_v30/vendor/slat/scSLAT` | `dfb2b01d6fd52d5eeb88b8f17a69be6daaacdad4`（`sources.json`，与官方 HEAD 一致） |
| GPSA | `.../baseline_extension_pre_v30/vendor/gpsa/gpsa` | `003feddfaaacf836bed1a597444878dbd47cbef0`（`sources.json`） |
| STalign | `Xing-v26/experiments/benchmark_expansion_v26/vendor/stalign/STalign` | `b2068edc98974efa54537eca194736e177bbe11d`（`SOURCE.json`，2023 快照） |
| PASTE | `Xing-v26/3d-OT-main/Benchmarking/paste` | 快照，`THIRD_PARTY.md` 说明 POT0.9 回调兼容补丁 |
| PASTE2 | `Xing-v26/3d-OT-main/Benchmarking/paste2` | 同上 |
| CAST（额外，不占 8 篇名额） | `.../benchmark_expansion_v26/vendor/cast` | `3ebcf4fbe1e43dbbb9ae92ecd07e93562e156160` |

`THIRD_PARTY.md` 明确记录：vendor 为**未修改的选定源码**；wrapper 仅省略未用的 atlas 可视化导入；PASTE 回调为 POT0.9 适配；**不得把兼容补丁描述为新方法贡献**。

### 4.4 8 篇中服务器缺源码的 4 个

`STAIR`、`Spateo`、`STAligner`、`SPIRAL` 在 `~/xjj/` 有界搜索中**未找到源码目录**。
但存在 `environment_staligner.yml`、`environment_spiral.yml`、`environment_precast.yml` 等环境文件，
以及 `RUN_BASELINES_CN.md` 中 STAligner / SPIRAL 的既往运行说明（属 SpaSDA 项目，DLPFC embedding 指标，非配准）。
→ 按用户指令**下载补齐**，见 §7。

### 4.5 既有重要对照（附件第 100 条）

- **PASTE / PASTE2**：源码已在（§4.3）；`aggreg_venv` 有 `paste` 包；`aggsweep_work/aggsweep/paste_adapter.py`、`paste_compat.py`、`slat_adapter.py` 是既有适配经验。
- **same-information UOT+TPS**：**澄清**——它不是独立外部包，而是 v26 框架内的控制方法
  `same_info_uot_tps`，实现位于
  `~/xjj/Xing-v26/experiments/benchmark_expansion_v26/fit.py` 的 `NAMED_METHODS`（L25、L81–84），
  依赖同目录 `controls.py` 等。**按附件要求按既有项目路径定位，不自行实现同名替代品**；
  其原生输入是 v26 的 pair 格式，套到本轮 12 对需写输入适配器并明确标注。
- 既有 `outputs/p5_cost/pilot/seed0/b2/eval_best/per_pair.csv` 是**本轮我们方法 A0+P3+B2 的现成结果**（同一 manifest、同一冻结 B2 seed0、同一评测口径），
  按附件第 92 条"保留现有 B2 seed0 checkpoint，不重选自己的模型"复用；checkpoint `outputs/p5_cost/pilot/seed0/b2/best.pt` 在服务器上已核实存在。

---

## 5. ⚠️ 输入契约的根本差异（必须在报告中如实说明）

8 篇方法绝大多数是为**"两张独立切片 / 两个同类型点集"**设计的配准：假设两侧都是细胞或都是 spot，用表达相似性 + 空间结构找对应。
而本轮 A 是 **N 个单细胞**，B 是 **M 个由同一批细胞计数求和得到的聚合 spot**（`Y = R^T X`），M ≪ N。
即本轮对基线而言是**降分辨率对应推断**，不是标准切片配准。由此带来必须显式处理的适配点：

1. **点数不等且允许多对一**：不可强加一对一约束（附件第 46 条针对 SLAT 已明确）。
2. **B 的表达是求和计数**，量级与分布和单细胞不同；官方 HVG / normalize / 空间邻接图预处理的语义会变化，必须按各自官方预处理执行并**记录实际做法**（附件第 93 条）。
3. **大量空 spot**（0.15–0.70）计数全零，可能使某些官方预处理退化或报错；空 spot 判定**只能看可观测计数**。
4. **spatial graph 构建**：B 侧 spot 网格 + `fine_halfwidth` 可用于构图；不得从 truth 的 `n_cells_fine` 或成员关系构图。
5. **输出类型必须显式登记**：连续变换 / 预测坐标 / 软计划 / 硬对应 / 仅嵌入。仅有嵌入 → 坐标与对应指标 `NA`，标记"未完成坐标配准"；需要后处理派生坐标时**单列 adapter-derived**，不冒称作者原生结果（附件第 94、95 条）。
6. **真值隔离**：`gt`、`spot_of_cell_fine`、`n_cells_fine`、`labels_source` 一律不进入任何输入、初始化或选参；只用于最终统一评分。

---

## 6. 实施顺序与不可跳过的约束

- 顺序按附件第 91 条：**3d-OT → SLAT → Spateo → STalign → STAIR → GPSA → STAligner → SPIRAL**。
  这是工程顺序，**不得根据成绩选择性丢弃某个方法**。
- 首轮统一 12 个 `shift_val` 开发任务；任何适配/参数选择只能用开发数据并**记录规则**（附件第 92 条）。
- 先跑各方法官方示例，再用**同一对小任务**验证输入输出（附件第 90 条）。
- 记录每方法真实训练/适配时间、推理及端到端耗时、显存/内存、初始化与失败原因；
  区分**跨任务有监督训练**与**逐对无监督拟合**（附件第 96 条）。
- 随机方法按固定种子重复；我们冻结的 seed0 权重**不得**通过重复推理伪装成 3 个独立训练 seed（附件第 97 条）。
- 独立 embryo2 仅在方法配置锁定后评估；z2/z5 开发结果**不称独立组织测试**。
- 本轮**不修改我们的模型、不开展消融、不参数扫描、不包装创新点**；交付是可复现的基线主表与逐任务明细。

---

## 7. 缺失仓库下载与上传状态

| 方法 | 官方仓库 | 本地状态 | 服务器上传 |
| --- | --- | --- | --- |
| STAIR | `yuyuanyuana/STAIR` | 已 clone，commit `ea8e4750de4838c2a85f84a6627c3fb4e08ab9c8` | 待上传 |
| STAligner | `zhoux85/STAligner` | 已 clone，commit `85ca4ce34072a37b949733aa55a3d3854ed89038` | 待上传 |
| SPIRAL | `guott15/SPIRAL` | ZIP 下载中（仓库 154 MB，git 通道 502，改用 codeload + 重试） | 待上传 |
| Spateo | `aristoteleo/spateo-release` | ZIP 下载中（仓库 34 MB） | 待上传 |

本地脚本 `baselines/fetch_vendor.py`，日志 `baselines/fetch_vendor.log`，结果 `baselines/vendor_clone.json`。
**服务器 git 通道不通，故以 ZIP 快照 + GitHub API commit SHA 作为 provenance，不伪造 `.git`。**

---

## 8. 阻塞与未完成（如实列出）

| 项 | 状态 |
| --- | --- |
| 服务器连接 / 数据 / 主环境依赖 | **无阻塞**，已实测 |
| 8 篇官方源码 | 4 篇已有（含 commit）；4 篇本地下载中，服务器未上传 |
| 服务器 GitHub 直连 | **不通**（超时/502）→ 已改本地下载再上传 |
| 各方法能否在"细胞→聚合 spot"契约下产出合法坐标输出 | **尚未验证**，属阶段 C；可能大量方法只能记为 `输入不兼容` 或 `仅嵌入` |
| 独立环境安装（STAIR/Spateo/STAligner/SPIRAL 依赖） | **尚未执行**，属阶段 B |
| 官方示例与小任务最小运行 | **尚未执行**，属阶段 C |
| 12 对全量对比、统一评分、5 个交付文件 | **尚未执行**，属阶段 D/E |
| 独立 embryo2 测试 | 本轮不执行（方法与配置未锁定） |
| TPS/UOT+TPS 输入适配 | 已定位实现，尚未适配到本轮 12 对 |

## 9. 阶段 A 结论

真实接口、数据尺度、真值隔离、评估口径、既有代码与环境、网络限制、以及最关键的**输入契约差异**均已定位。
服务器**无硬性阻塞**，但存在两个必须持续如实记录的风险：
（a）4 篇方法源码与外部依赖需经"本地下载 → 上传 → 独立环境安装"链路；
（b）多数基线原生假设"两张同类型切片"，套到聚合 spot 上可能只产出嵌入或无法运行，届时按附件第 98 条记为 `输入不兼容` / `仅嵌入` / `运行失败`，**不虚构数值**。
可进入阶段 B。

---

## 10. 阶段 B / C / D 执行记录（补记；第 7、8 节为阶段 A 当时状态，已过期）

> 本节为后续实际执行的追记。第 7 节"待上传 / ZIP 下载中"、第 8 节"尚未执行"均已被下列事实取代；
> 保留原文是为了不改写历史产物。

### 10.1 阶段 B：仓库、环境与依赖（已完成）

- 4 个缺失仓库全部下载成功并上传服务器，`baselines/vendor_clone.json` / `vendor_manifest.json` 记录 commit 与逐文件 sha256：
  STAIR `ea8e475…`、Spateo `1bd8a35…`、STAligner `85ca4ce…`、SPIRAL `5e043a9…`。
  打包 `vendor_upload.tar.gz`（318 entries，6.78 MB，POSIX 路径），服务器解压到 `baselines/vendor/`。
- 服务器 GitHub 直连不通 → 本地 codeload ZIP；依赖走清华 PyPI 镜像。**AggReg 主环境 `~/xjj/aggsweep_work/venv` 未被污染**。
- 新建隔离环境：
  - `baselines/env_staligner`（基于 spapath `--system-site-packages`）：annoy 1.17.3、hnswlib 0.8.0、本地下载的 `torch_sparse-0.6.18+pt21cu118` 预编译 wheel → `STALIGNER_OK`。
  - `baselines/env_spateo`（同上）：pyvista、shapely、opencv-python-headless==4.10.0.84、colorcet；**numpy 钉在 1.26.4**（opencv 5.x 曾把 numpy 升到 2.2.6，导致 h5py/scipy 报 `numpy.dtype size changed`）→ `SPATEO_DEEP_OK`。
  - spapath 额外安装 `pytorch-revgrad 0.2.0`（后发现 SPIRAL vendor 自带该包；安装无害，已记录）。
- `stage_c_imports.py` 逐个验证**作者入口的深度 import**（不是只 import 顶层包），结果见 `baselines/stage_c_imports.json`。
  据此把 3d-OT / STAIR / GPSA 从无 scanpy 的 `aggreg_venv` 迁到 `env_slat`（py3.11，scanpy+torch+torch_geometric 齐备）。

### 10.2 阶段 C：适配器与最小运行（已完成）

统一契约写在 `baselines/common.py`（`PairData`、`OUTPUT_TYPES`、`STATUS`、`load_pair` 只读可观测量、`score_*` 复用 `eval_p3.py::ntre`）。
驱动为 `baselines/run_all.py`（按方法指定解释器与 PYTHONPATH）+ `baselines/run_method.py`（单方法单对，真值只在最终评分块打开）。
`baselines/methods.py` 为 9 个适配器。最小 pair 固定 `shift_n256_f8-16_k1_p0012`（N=256, M=17, G=351），恒等基线 warp nTRE = 0.0477415。

| 方法 | 官方入口 | output_type | warp | corr acc | 墙钟 |
| --- | --- | --- | ---: | ---: | ---: |
| 3d-OT | `threeDrecon.pairwise_dpca_and_train` + `single_modialty.UnifiedModel/train` | `predicted_coords` | 0.20840 | NA | 74.5 s |
| GPSA | `gpsa.VariationalGPSA`（沿用 v26 `fit_gpsa` 调用链） | `continuous_transform` | 0.01085 | NA | 8.4 s |
| PASTE（对照） | `paste.pairwise_align` | `soft_plan` | 0.02839 | 0.6211 | 4.9 s |
| SLAT | `Cal_Spatial_Net/load_anndatas/run_SLAT/spatial_match` | `hard_correspondence` | 0.01505 | 0.6289 | 9.7 s |
| SPIRAL | `spiral.CoordAlignment.CoordAlignment`（仅第二阶段） | `continuous_transform` | 0.03044 | 0.4883 | 14.8 s |
| STAIR | `Loc_Align.init_align` → `initial_alignment` | `continuous_transform` | 0.01143 | NA | 4.3 s |
| STAligner | `train_STAligner` + `ICP_align` | `continuous_transform` | 0.08511 | NA | 25.2 s |
| STalign | `rasterize/LDDMM/transform_points_source_to_target` | `continuous_transform` | 0.01124 | NA | 14.5 s |
| Spateo | `morpho_alignment.morpho_align`（见下方失败记录） | `continuous_transform` | 0.00296 | 0.0898 | 4.3 s |

**9/9 方法在小任务上均产出合法坐标或对应输出，无一为 `embedding_only`。**
3d-OT（0.2084）与 STAligner（0.0851）明显差于恒等基线，按附件口径将在主表标 `ok_poor`，**不丢弃、不写成失败**。

### 10.3 阶段 C 真实失败与修复（逐条，全部保留 traceback）

| # | 方法 | 报错 | 根因 | 处理 |
| --- | --- | --- | --- | --- |
| 1 | PASTE | `'str' object has no attribute 'from_numpy'` | 误传 `backend="ot"` 字符串，作者签名要 backend 对象 | 去掉该参数；补 `paste_compat.patch_paste()` |
| 2 | STalign | `module 'STalign' has no attribute 'rasterize'` | vendor `__init__.py` 为空 | 复用 v26 `external.py::load_stalign`，AST 剥离未用 atlas imports |
| 3 | 3d-OT / STAIR | `No module named 'scanpy'` | aggreg_venv(py3.12) 无 scanpy | 迁到 env_slat |
| 4 | 3d-OT | `No module named 'rpy2'` | `utils.py` 模块级无条件 import rpy2/mclust（服务器无 R） | AST 剥离顶层 rpy2 语句，数值代码不变；`obs['truth']` 填常量占位 |
| 5 | Spateo | `No module named 'pyvista' / shapely / cv2 / colorcet` | 3D 可视化依赖链 | 独立 env 安装；numpy 钉 1.26.4 |
| 6 | Spateo | `align_preprocess() got an unexpected keyword argument 'layer'` | **选定 commit 自身内部 API 不一致**：`paste.py` 用旧 `layer=` 调新版 `deprecated_utils.align_preprocess(rep_layer=…)`，且解包 7 个返回值而新版返回 8 个 | 不修改作者源码；改用**同一 commit 的另一官方入口** `morpho_align`（`models=[B,A]` 使 A→B） |
| 7 | 3d-OT | `RuntimeError: selected index k out of range` | 作者 `otk=200` > M=17，`ot.sinkhorn` 的 `topk(distances,k=dist_k)` | `otk=min(200,M)`、`simk=min(5,otk)`，记录在 `init` |
| 8 | GPSA | `Expected all tensors on same device (cpu and cuda:0)` | 作者模块级全局 `device="cuda" if available` 硬编码 | 适配跟随同一 device；记录 `device_override` |
| 9 | STAligner | `n_neighbors=51 > n_samples_fit=17` | `Cal_Spatial_Net` 默认 `max_neigh=50` | `max_neigh=k=min(10,M-1)` |
| 10 | SPIRAL | `UnboundLocalError: ref_id` | `meta.csv` 的 `'0'/'1'` 被 pandas 读成整数，作者 `AlignClust` 匹配不到 batch | 改用非数字 batch 标签 `B`/`A` |
| 11 | SPIRAL | `module 'ot.gromov' has no attribute 'cg'` | POT≥0.9 移除该 re-export | `ot.gromov.cg = ot.optim.cg`（同一求解器、签名一致） |
| 12 | SPIRAL / 3d-OT | R/vegan、mclust 不可用 | 服务器 `NO_R` | SPIRAL 跳过在单一共享 cluster 下本就为空操作的 `AlignCoordSpecific`；明确标注**非作者完整流程** |

所有补丁均为「兼容/输入适配」，**没有重新实现任何同名方法，也没有改动作者的数值函数体**；每项在 `result.json::init` 中逐条登记。

### 10.4 阶段 D：12 对全量运行（进行中）

固定配置（运行前锁定，未按成绩调整）：`seed=0`、`--niter 200`、`--epochs 30`、`--stalign-niter 200`、
`--device cpu`（GPSA 跟随作者硬编码 cuda）、`--timeout 3600`、`--resume`。
分两个后台批次：`full_v1_main`（8 个较轻方法）与 `full_v1_3dot`（3d-OT 单独，计算最重）。
阶段 C 的最小 pair 结果与全量配置一致，`--resume` 复用其 `ok` 结果，不重复计算。
逐对 result.json 记录 `train_or_fit_s / inference_s / end_to_end_s / end_to_end_wall_s / peak_cpu_mb / peak_gpu_mb / init / commands / reason`。
本轮所有方法都是**逐对无监督拟合**（`seed_scope` 逐项登记），**不存在跨任务有监督训练**；
冻结的 seed0 权重只复用一次，未伪装成 3 个独立训练 seed。

### 10.5 仍未闭合（不写成已完成）

- same-information UOT+TPS：定位到 `Xing-v26/experiments/benchmark_expansion_v26/fit.py::same_info_uot_tps`，
  是 v26 框架内的命名控制方法而非独立包；其既有结果基于 Broad36/Stress117/DLPFC6 与不同真值/尺度，
  **不混入本轮主表**，本轮未重跑、未实现同名替代品。
- 独立 embryo2 组织测试：本轮不执行。
- 多数方法为最小运行预算（epochs / niter / inducing 低于作者默认），SPIRAL 与 STAIR 非作者完整流程；
  这些偏差已在每行 `init`、README 与报告中显式标注，不能解读为作者原生性能。
- 3d-OT / STAligner 属于 `ok_poor`（成功但效果差），不做任何调参挽救。

---

## 11. 阶段 D / E 最终执行记录（补记；第 10.4 节「进行中」与其配置一致性表述已过期）

第 10 节保留为阶段 A/B/C 当时的历史记录，**不改写**；以下为本轮恢复执行后的真实终态。

### 11.1 全量运行完成

两个后台批次均已正常退出：

- `full_v1_main`：`PASTE SLAT STalign Spateo STAIR GPSA STAligner SPIRAL`，日志 `outputs/baselines/full_v1_main.log`。
- `full_v1_3dot`：`3d-OT` 单独，日志 `outputs/baselines/logs_full_v1_3dot/receipts.json`。
- `full_v1_p0012_locked`：收尾重跑批次（见 11.2）。

`baselines/finalize_after_full.py` 在两个驱动退出后自动执行：p0012 锁定配置重跑 → plan 重算 → 108 行审计 → 生成 5 个交付文件。
最终审计 `outputs/baselines/final_audit.json`：**108/108 `result.json`，0 problems，全部 `ok`**，
`epochs_budget=30`、`niter_budget=200`、`seed=0`、`registration_completed=True` 全通过。
`outputs/baselines/summary.csv` 的 `ok_poor` 由修复后的分类逻辑给出，只有 3d-OT 落入该状态。

### 11.2 对第 10.4 节两处表述的更正（真实发现，已修复）

1. **「阶段 C 最小 pair 与全量配置一致」不成立。** 实测 p0012 有 6 个方法的结果写的是
   `epochs_budget=100`（PASTE / SLAT / STalign / STAIR / SPIRAL / STAligner），而阶段 D 锁定为 30。
   其中 PASTE/SLAT/STAIR/STalign/SPIRAL 的适配器不消费 `epochs`，STAligner 用 `max(520, epochs)`，
   **数值不受影响，但元数据不一致**。已把 6 份 smoke 结果归档到 `outputs/baselines/smoke_archive/`，
   STAligner/SPIRAL 由主批次按锁定配置重算，另外 4 个方法由 `full_v1_p0012_locked` 重跑。
   最终 108 行统一为 `epochs_budget=30`。这是工程一致性修复，**不是按成绩重选结果**。
2. **`plan_eff_cols` 口径与冻结 B2 表不一致。** `common.score_plan` 初版用原始 `Pi`（行和 1/N）算熵，
   而 `eval_p3.py::metrics` / `eval_p5.py` 用 `cond = N*Pi`（行和 1）。已对齐官方定义，
   并从保存的 `paste_plan.npy` / `spiral_gwd_plan.npy` 重算派生字段（审计 `plan_rescore_audit.json`，24 行），
   **未重跑任何方法**，坐标/状态/耗时/输出类型未改动。PASTE 有效列数由 ~1.007 修正为 ~1.116。

### 11.3 Spateo 的 plan 指标记 NA（契约有效性判定）

实测 `morpho_align` 返回的对齐矩阵行和为 `1e-11 ~ 1.0`（均值约 0.14），不满足 `Pi` 行和 `1/N` 契约；
继续计算会得到 `plan_row_err≈1.0`、`plan_eff_cols<1` 这类不可能值。
因此 12 行 `plan_*` 全部记 NA（`baselines/fix_spateo_plan_scope.py`，审计 `spateo_plan_scope_audit.json`），
`methods.py::run_Spateo` 已改为不再输出 `plan`。其 `argmax` 得到的 A→B 硬对应仍合法，
`correspondence_acc` 保留并标注为 adapter-derived；warp 主结果 0.00284 不变。
PASTE 与 SPIRAL 的计划行和严格为 `1/N`，计划指标保留。**这不是按成绩丢弃方法或指标**。

### 11.4 汇总脚本修复

`baselines/summarize_baselines.py` 原有 `ok_poor` 分支不可达（`len(oks)==12` 时恒返回 `ok`）。
已抽出 `classify()`：优先按失败状态分类，全部 12 对成功且 warp 均值不优于恒等基线时才记 `ok_poor`。
另新增：缺失逐对结果显式补 `run_failed` 行（不再静默消失）、`per_pair.csv::overall_status`、
`--out` 试运行目录、1.3 时间/资源表、PASTE 的 `author_full_workflow` 不再显示 `None`。

### 11.5 最终主表（12 对 `shift_val`，warp nTRE 口径与 `eval_p3.py::ntre` 一致）

| 方法 | 状态 | 输出类型 | warp nTRE | PCK@1% | corr acc | 端到端(s) |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| identity（不配准） | control | identity_coords | 0.04961 | 0.0195 | NA | NA |
| `ours_A0_P3_B2_frozen` | ours_frozen | soft_plan | 0.01885 | NA | 0.8133 | NA |
| Spateo | ok | continuous_transform | 0.00284 | 0.9533 | 0.0265 | 5.9 |
| STAIR | ok | continuous_transform | 0.00622 | 0.7520 | NA | 5.9 |
| GPSA | ok | continuous_transform | 0.01516 | 0.3654 | NA | 9.0 |
| SLAT | ok | hard_correspondence | 0.01598 | 0.2987 | 0.4366 | 7.8 |
| STalign | ok | continuous_transform | 0.01757 | 0.2400 | NA | 20.2 |
| PASTE（对照） | ok | soft_plan | 0.03144 | 0.4271 | 0.6396 | 4.4 |
| SPIRAL | ok | continuous_transform | 0.03842 | 0.3355 | 0.4696 | 15.5 |
| STAligner | ok | continuous_transform | 0.03978 | 0.2780 | NA | 58.6 |
| 3d-OT | **ok_poor** | predicted_coords | 0.25424 | 0.0000 | NA | 161.4 |

- 恒等基线均值 0.04961；冻结 `A0+P3+B2` 0.01885。8 篇基线 + PASTE 全部 12/12 实际运行成功，
  **没有按成绩丢弃任何方法**；3d-OT 是唯一 `ok_poor`（成功但比不配准更差）。
- STAligner 全量均值 0.03978（阶段 C 小任务 0.08511），仍优于恒等基线，因此**不是** `ok_poor`；
  第 10.2 节基于单个小任务的预测在本轮被真实全量结果推翻，如实更正。
- 「warp 更低」不等于「方法更优」：多数基线输出刚体/连续形变坐标，我们的方法是软对应计划，
  目标函数、输出类型、监督信号均不同；冻结 B2 的 median/p90/PCK/plan_acc 在冻结表中未存储，记 NA。
- 冻结臂 `b2` 是 P5 pilot 的「完整边网络 + 聚合残差输入置零」对照，**不是纯 P3**，不要改写标签。

### 11.6 交付文件（服务器 `outputs/baselines/`，已同步本地同名目录）

`baseline_status.csv`、`per_pair.csv`（132 行 = 108 基线 + 12 恒等 + 12 冻结 B2）、
`summary.csv`（11 行）、`README_REPRODUCE.txt`、`REPORT_BASELINES.md`。
附带审计：`final_audit.json`、`plan_rescore_audit.json`、`spateo_plan_scope_audit.json`、
`smoke_archive/`（6 份归档 smoke 结果）、三份 `receipts_*.json` 与运行日志。

### 11.7 仍未闭合（与 10.5 一致，不写成已完成）

- same-information UOT+TPS 仅按既有 v26 路径定位，未重跑、未实现同名替代品；其既有数值不可混入本表。
- 独立 embryo2 组织测试未执行；`z2/z5` 是同一 seqFISH 切片的两个光学 z 平面，不是独立组织测试。
- 未做多 seed 重复；所有基线为逐对无监督拟合，统一 `seed=0`。
- 多数方法为最小运行预算，SPIRAL / STAIR 非作者完整流程；Spateo 用同一 commit 的 `morpho_align`
  而非 `paste_align`。全部偏差逐项写在 `init`、`README_REPRODUCE.txt` 与 `REPORT_BASELINES.md`。
