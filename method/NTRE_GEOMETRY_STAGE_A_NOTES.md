# nTRE / G0—G3 阶段 A 只读核查笔记

工程：`C:/Users/Lenovo/WorkBuddy/空间转录/agg_consistent_reg` ↔ 服务器 `~/xjj/agg_consistent_reg`

## 1. 冻结资产（本轮不重训）

- A0 编码器 / 匹配器 / 容量头：`outputs/a0_capacity/seed0/best.pt`（`use_feedback_inference=True` 显式覆盖）。
- B2 代价网络：`outputs/p5_cost/pilot/seed0/b2/best.pt`，`head_mode=edge_zerores`，`step=1000`。
  注意：**b2 是 P5 pilot 的「完整边网络 + 聚合残差输入置零」对照，不是纯 P3**，标签不可改写。
- 参考表 `outputs/p5_cost/pilot/seed0/b2/eval_best/per_pair.csv`：warp nTRE `0.0188522`、
  transport nTRE `0.0180036`、corr acc（逐对均值见 `summary.json`）。
- 配置 `configs/p5_cost.yaml::p3_locked`：`rounds=3, w_fine=1.0, w_coarse=0.1, lam_geo=1.0,
  lam_consistency=0.0, lam_trust=0.01, lam_reg=0.01, max_backtracks=3, merge_factor=2,
  eta_init=1.0, feedback_clip=5.0`；P5 追加 `w_delta_obj=1.0, residual_clip=5.0`。
- 开发集 `outputs/manifests_shift_v0/shift_val.jsonl` 12 对；feature PCA 为符号链接到
  `outputs/manifests_v0/feature_pca.npz`。

## 2. 推理链（只读定位）

- `aggreg/p5_inference.py::prepare_frozen`：构造 coarse view（来自 `observation.npz` 的
  `coarse_xy/coarse_halfwidth` + `parent`）、冻结 `za/zb_f/zb_c/c_feat_f/c_feat_c/n_hat`、
  调 `native_loop` 得到 `pi0`（P0 plan）与 `theta0`（prior / reg 参考）、算 `c_geo_*0` 与 `pi_c0`。
- `aggreg/p5_inference.py::solve_pair_p5`：3 轮，每轮 1 次 B2 `head(build_edge_state(...))`、
  2 次 `semi_uot`（fine + coarse）、一次共享几何拟合
  `model.geometry.fit(cat([src,src]), cat([tgt_f,tgt_c]), cat([w_f,w_c]), prior=theta0)`，
  再对 `E_p5` 做回溯接受。总 10 次 OT。
- `aggreg/models/geometry.py::AffineGeometry`：
  `projection_targets` = `box_geometry(apply_affine(src,theta), spot_xy, hw, pi)` 的 Pi 加权盒投影；
  `fit` = `aggreg/ops.py::weighted_affine`（设计阵 `[1,x]`，ridge=1e-5，prior 可选）；
  `cost` = 均匀 Pi 权重的盒投影平方距离 / `ls²`。
- `aggreg/ops.py::box_geometry`：逐点 clamp 到每个 spot 的可观测矩形，`q_ij=clamp(T(x_i))`，
  `z_i = (Σ_j pi_ij q_ij)/(Σ_j pi_ij)`；`cost_ij = ||T(x_i)-q_ij||²/ls²`。**Pi 行和 1/N，
  条件分配 p=N*Pi；行归一化在加权平均里抵消，不额外 softmax。**
- `aggreg/p3_inference.py::native_loop` 内部第一步会自己拟合初始 theta
  （`geometry.fit(src, pi0@target_xy, pi0.sum(1))`），随后每轮又拟合一次 →
  **必须提供显式 `init_transform` 入口**，否则 G2/G3 的 MNN 初值会被覆盖。
- `aggreg/predict.py::load_checkpoint`：从 state_dict 还原维度，`inference_iterations=200`。
- `eval_p5.py::build_caches` 会读 truth；本轮 runner 必须写自己的 observable-only cache。
- 统一评分口径：`eval_p3.py::ntre` / `eval_p5.py`：
  `err=||pred-gt||/D`，`D=meta["diag"]=8.611933407620953`，`pck_0.01=(err<0.01).mean()`；
  corr acc = `(argmax(N*Pi,1)==spot_of_cell_fine).mean()`。全 N 个源细胞，`gt` 全有限，
  `labels_source` 是细胞类型字符串（14 类），**不是 mask**；评分不筛细胞。

## 3. 数据契约实测

- A = 源细胞 `[N,351]`；B = 计数求和 fine spot `[M,351]`；`N≠M`。
- `coord_unit=pixel`, `coord_frame=pixel`, `normalization=none`,
  `observation_relation=shared_cells_sum`。
- `fine_halfwidth` 全为 `tile_fine/2`（例 `0.06729589`），`coarse_halfwidth` 为 `0.13459177`。
- `ls = ||ptp(source_xy)|| = 4.448861072638917`（模型 length_scale）；
  评分 `D = 8.611933407620953`。两者不同，稳健拟合将用可观测 `ls` 归一化并显式记录，
  **评分 D 不改**。
- `supervision.npz`：`gt [N,2]`, `spot_of_cell_fine [N]`, `n_cells_fine [M]`,
  `n_cells_coarse [Mc]`, `labels_source [N]`（字符串）。只在评分脚本打开。

## 4. 生成器形变（附件第二.7 条要求核对）

`meta.json::deform = "rigid"`，12/12 全部 `amp=0.0`，仅 `theta_deg`（−17°~+12.4°）与平移
`t`；**确为纯旋转平移，无非刚性形变**。主实验 G0—G3 仍保留现有 `AffineGeometry` 变换族；
按附件许可另记一个统一刚体拟合小对照（`R1`，全体任务同一设置，不按真值逐任务挑选）。

## 5. PCA-MNN 初始化（I0）来源

`baselines/methods.py::run_STAIR` 使用的最小适配初始化链：
`CP10K+log1p`（`_lognorm`）→ joint PCA(`k=min(30, G-1, N-1, M-1)`, `random_state=seed`)
→ `Loc_Align.init_align(emb_key="STAIR", num_mnn=1, use_scale=False)`
→ `STAIR.location.align_init.align_init_pair`：cosine 互近邻 → `best_fit_transform(A_pts,B_pts)`
（SVD 刚体）→ `transform_init`。这**不是 STAIR 完整模型**（未跑 HGAT 嵌入或 fine align），
报告中一律称 **PCA-MNN 初始化 I0**。
服务器 `aggreg_venv` 无 `scanpy`，但 `STAIR.location.align_init` /
`STAIR.location.transformation` 只依赖 numpy + sklearn + anndata，可**直接复用作者原函数**，
无需重写 MNN。基线主表 STAIR 逐对 warp 均值 `0.00622`（12 对逐值已取回作 I0 复现对照）。

## 6. 状态词汇与输出边界

- 本轮 5 组：`I0`（初始化参考行）、`G0`、`G1`、`G2`、`G3`，另可选 `R1` 小对照。
- G1 冻结 G0 最后 fine/coarse 计划，不重跑 OT、不调 B2；plan 对应准确率必须与 G0 逐位一致。
- G2/G3 的 warm start / P0 由各自带 `init_transform` 的 `native_loop` 产生，不复用 G0 计划。
- 所有接受/回溯判据只用可观测目标（deviance / 区域几何 / 姿态项），**不使用 truth 或 nTRE**。

---

## 7. 阶段 B / C / D / E 执行记录（最终态）

第 1—6 节保留为阶段 A 当时的只读核查笔记，不改写。

### 7.1 实际交付的代码

- `aggreg/geometry_refine.py`（新）：`pca_mnn_init`（复用作者 `initial_alignment`）、
  `region_projection` / `huber_weight` / `confidence`、`weighted_affine_normalized`
  （中心化 + 可观测 ls 缩放 + ridge=1e-6，可选刚体 Kabsch）、`robust_refit`（5 次 IRLS，
  固定 z/权重的单步 WLS 目标 + 姿态项 + 回溯）、`prepare_frozen_init`
  （`native_loop(init_transform=...)` 产生本组 P0/pi0，`theta0=I0`）、
  `solve_pair_geometry`（P5 循环的三个 hook）。
- `aggreg/p3_inference.py`：仅给 `native_loop` 加向后兼容的 `init_transform=None`；
  默认 `None` 时逐位等于原路径（接口审计 `theta/pi/warp` max abs = 0）。
- `run_ntre_geometry.py`、`eval_ntre_geometry.py`、`check_ntre_interface.py`、
  `configs/ntre_geometry.yaml`、`scripts/run_ntre_geometry.sh`。
- **runner 不读 `supervision.npz`**；只有 `eval_ntre_geometry.py` 读。

### 7.2 真实失败与修复（保留日志，未改写历史产物）

1. `robust_refit` 的 `theta_fit` 为 float64 而 `source_xy` 为 float32 →
   `RuntimeError: expected mat1 and mat2 to have the same dtype`。
   修复：WLS 解出后 `.to(dtype=source_xy.dtype)`，`theta_start` 也统一 dtype。
2. 初版回溯**把被拒绝的候选仍写回 theta**，且接受目标在候选处重新投影 z（目标漂移），
   导致 G1 5 步只接受 1 步、`E_last > E_first`。
   修复：单步内固定 z/权重，接受目标 = 精确归一化 WLS 目标 + 姿态项；拒绝即保持上一姿态。
   修复后 G1 5/5 接受、目标单调下降。
3. 刚体族 R1 从**仿射起点**回溯永远无法改善目标（仿射起点不在刚体可行集内），
   5 步全被拒、结果退化成 G0。修复：对 R1 小对照显式采用「受约束 WLS 极小解、无回溯」，
   并在 `robust_records_json::acceptance_rule` 标注；G0—G3 主实验始终用回溯。
4. 首版 I0 的 `walltime_s` 只记 payload 构造时间（0.0003s），不是 PCA-MNN 计算耗时。
   修复：runner 实测 `pca_mnn_init` 调用（约 0.47s/对），写入 `init_compute_s`，
   并计入 G2/G3 的 `end_to_end_s`。**修正前表格归档在 `_run_v1/`，数值预测未变**。
5. 报告图 2 原始步序在不同组间语义不对齐 → 增加 (b) 语义检查点面板，
   直接显示 `r1_fit` 跳升；图 3 增大 G3/I0 标记以区分 gt。

### 7.3 复现与接口检查

- 12/12 G0 逐对与 `b2/eval_best/per_pair.csv` **逐位相同**（warp 0.018852156419655538、
  acc 0.8133138020833334、transport 0.018003640013258618）。
- 12/12 I0 逐对与基线主表 STAIR **逐位相同**（均值 0.006222576730056707）。
- `interface_audit.json::all_pass=True`：求解器 hook 全关时与 `solve_pair_p5` 逐位一致；
  G1/R1 计划与 G0 逐位一致；`theta_init` vs 循环起点 2.3e-8；I0 vs warm start 差 0；
  初始化未重复应用；P0 来自本组 `native_loop`。

### 7.4 全量结果（12 对，统一评分）

`I0 0.006223` → `G0 0.018852` → `G1 0.016218` → `G2 0.013189` → **`G3 0.008964`**；
刚体小对照 `R1 0.005692`。四组主实验 G1/G2/G3 均 **12/12 改善**，
G3 相对 G0 −0.009888（−52.4%），plan acc `0.8133 → 0.8232`，transport `0.018004 → 0.015683`，
PCK@1% `0.2266 → 0.6353`，**达到 0.01 以下**（9/12 单对达标，G0 为 0/12）。
代价：端到端 0.546s → 1.580s，几何更新 3 → 15，OT 调用保持 10，无新增参数。

**误差来源定位**：`r1_after_ot` 与 I0 完全相同（OT 不改 T），
退化发生在**每轮共享几何拟合 `r1_fit`**（G2 0.006223 → 0.010546，占总退化 62%）。
G3 的稳健+姿态锚把该步压到 0.009156、最终只丢 0.002742。
`native_loop` 自己拟合的 theta 单独评分 0.019592（≈G0 水平），
本轮显式 `init_transform` 入口避免它把 I0 覆盖掉。
R1 说明**仿射自由度**是主要残余误差来源（生成器 12/12 为 `deform=rigid, amp=0`）。

**归因**：位置收益主要来自 PCA-MNN 初始化；I0 单项降幅 0.012630 已超过 G3 全部降幅，
稳健拟合 + 姿态约束只追回原始求解器会吃掉的 0.006966 中的 0.004224。
不能把降幅写成 B2 或稳健拟合的学习贡献。

### 7.5 附件第六.5 条有限工程检查：未执行

`lambda_anchor ∈ {0.01, 0.1, 1.0}` 网格的前提是「G3 没有改善」。
G3 12/12 改善且达到目标，故**未触发、未扫描、未调参**，`lambda_anchor=0.1` 保持预置值。

### 7.6 交付与同步

`outputs/ntre_geometry/`：`per_pair.csv`(72)、`summary.csv`(6)、`trajectory.csv`(816)、
`run_record.json`、`eval_summary.json`、`predictions/`(72 npz)、`logs/`(72 json)、
三张 PNG、`_interface_check/`、`_run_v1/`（历史表格）。
根目录新增 `REPORT_NTRE_GEOMETRY.md`、`outputs/ntre_geometry_full.log`、
`outputs/ntre_geometry_eval.log`。服务器与本地同步，md5 校验一致。
