# P5 阶段 A：工程只读核查笔记

日期：2026-11-12
执行范围：只读检查。**本阶段未修改任何既有代码、未训练、未评测。**
工程副本：本地工程副本 与服务器 `~/xjj/agg_consistent_reg/` 逐文件 md5 一致（见下表），服务器连接已实际验证可用（非假定）。

---

## 1. 服务器连接、依赖与产物状态（已实测）

| 项 | 实测 |
| --- | --- |
| 连接 | 可用；工作目录 `/data01/GaoGuangLai_Grp/JiangWenDuo/xjj/agg_consistent_reg/` |
| Python | 必须用 `~/xjj/aggsweep_work/venv/bin/python`（scipy 1.18.1 / torch 2.7.1+cu126）；系统 python 缺 scipy |
| 设备 | CUDA 可用，Tesla P100-PCIE-16GB |
| 冻结底座 | `outputs/a0_capacity/seed{0,1,2}/best.pt` 均存在；step 599/199/999 |
| P3/P4 产物 | `REPORT_P2/P3/P4.md`、`p2/p3/p4_*`、`outputs/p3/`、`outputs/p4/` 均在，未改动 |
| 代码版本 | 无 git 仓库；以 md5 作为版本标识 |

核心文件 md5（本地＝服务器）：
```
413ded001d1d18dd71da5e811a8eb26f  aggreg/p3_inference.py
3c37cc7eab1fb85cd7c2ec43016a41a5  aggreg/ops.py
aed6a765792dcb98a9f091deaa8659d7  aggreg/predict.py
07d05966dc4eaa245784d9252ef606f8  run_p3.py
ad8b886d220a26181ec8b48f787beb2e  aggreg/models/model.py
39aa8db3f4ca7afe7d76fcb4b7b72ea3  aggreg/data/nested_builder.py
```

---

## 2. 真实函数接口（按实际代码，不按文件名猜）

| 用途 | 真实位置 | 签名 / 返回 |
| --- | --- | --- |
| 细/粗多视图求解 | `aggreg/p3_inference.py::solve_pair(model, obs, coarse_features, cfg=None, coarse_lattice=None)` | 返回 `pi, pi_coarse, n_hat, n_hat_coarse, theta, ls, rounds, ot_calls, walltime, n_iterations, pred_xy_warp, pred_xy_transport, coarse_view` |
| 原生反馈 warm start | `aggreg/p3_inference.py::native_loop(model, obs, n_rounds=None, iterations=None)` | `pi, n_hat, theta, ls, rounds, ot_calls, ...`；P0 与 theta0 来自这里 |
| 粗视图构造 | `aggreg/p3_inference.py::construct_coarse_view(fine_xy, fine_halfwidth, fine_counts, merge=2, coarse_xy=None, coarse_halfwidth=None)` | 用 `coarse_xy` 的 cKDTree 最近中心反推 `parent`，并 `np.add.at` 得 `Y_c = R^T Y_f` |
| Semi UOT | `aggreg/ops.py::semi_uot(cost, n_hat, epsilon=0.05, tau_b=1.0, iterations=80)` | **log-domain Sinkhorn，纯 torch，可微**；返回 `(Pi, logPi)`，行硬约束 `1/N`，列软约束 `b=n_hat/N` |
| 聚合重建 | `aggreg/ops.py::count_observation(pi, source_counts, target_counts, eta=None, beta=None, h=None)` | 返回 `(expected, deviance, gradient_pi)`；`expected = eta*(N*pi).T@X + beta*h`，默认 `eta=1, beta=0`；`deviance` 已按 `y.sum()` 归一 |
| 梯度归一 | `aggreg/ops.py::normalize_aggregation_gradient(gradient, first_order=True, clip=5.0)` | detached RMS 归一并截断 |
| 几何 | `aggreg/models/geometry.py::AffineGeometry` | `cost(theta, ...)` 返回 `[N,M]` 的 box 距离平方 / `ls²`；`projection_targets` 内部对 pi、theta **detach**；`fit` 用 `weighted_affine`（float64 solve） |
| 冻结特征 | `aggreg/data/feature_pca.py::transform_features` | 256 维，`library-normalize → log1p → center → PCA`；train split 拟一次，全视图共用 |
| 冻结模型头 | `aggreg/models/model.py::AggRegModel` | `adapter`(256→64 L2)、`capacity`、`feature_cost(za,zb) = -(za@zb.T)/sqrt(64)`、`alpha_raw` |
| checkpoint 载入 | `aggreg/predict.py::load_checkpoint(path, use_feedback=None, inference_iterations=None)` | 从 checkpoint config 读 `inference_iterations=200`、`epsilon=0.05`、`tau_target=1.0`、`refinement_rounds=3` |
| 观测构造 | `run_p3.py::build_observation(pair_dir, extractor)` | 返回 `(Observation, coarse_view, coarse_features, meta, (coarse_xy, coarse_halfwidth))`；**只读 observation.npz，不读 supervision.npz** |
| 真值载入 | `aggreg/data/nested_builder.py::load_pair(pair_dir)` | 返回 `(obs_arrays, sup_arrays, meta)`；sup 内含 `gt, spot_of_cell_fine, n_cells_fine, n_cells_coarse` |
| 对应 NLL | `aggreg/losses.py::correspondence_loss(logpi, cell_to_spot, n_source)` | `F.nll_loss(logpi + log N, ...)` |

**checkpoint 标志**：A0 三个 `best.pt` 都没有 `model_flags` 字段，只有 `ablation='a0_capacity'`、`config='configs/ablations/a0_capacity.yaml'`。P5 必须显式记录 `model_flags`（由 `checkpoint_uses_feedback` 解析得 `use_feedback=False`）以及推理期显式覆盖 `use_feedback=True`，不得静默猜测。

---

## 3. 尺度契约（实测数值）

- `Pi` 行和 = `1/N`（实测最大误差 4.66e-10），`P = N*Pi` 行和 = 1；列软约束，`|Pi.sum(0) - n_hat/N|` 均值约 1.3e-3（非空约束）。
- `eps_OT = model.eps = 0.05`，`tau_b = 1.0`，`rho = tau/(tau+eps) = 0.9524`，`iterations = 200`（推理），`n_rounds = 3`。
- 计数：`X [N,351]`、`Y [M,351]` 为原始整数计数（float32 载入），基因顺序一致；`Y_hat = P^T X` 实测范围 0.029–145.2，与 `Y` 同尺度，**无捕获效率项、无背景项、无 log-normalized 相加**（`exposure_mode: fixed_one`, `background_mode: fixed_zero`）。
- `deviance = Σ(expected - Y + Y log(Y/expected)) / ΣY`；实测一对 shift_val dev=0.455。
- 因此 P5 的 `e_j = (Y_j - Y_hat_j)/sqrt(Y_hat_j+1)` 可以直接用 `count_observation(...)["expected"]` 构造，不需要另建前向模型。
- 粗层：`Y_c = R^T Y_f`（parent 求和，已断言精确）；`n_hat_c = R^T n_hat`（`index_add_` 推送），**不独立拟合、不归一化总量**。
- `observation_relation = shared_cells_sum`，四个 split 全部满足精确求和等式，适用 L_agg。

## 4. 真值成员映射与任务契约（全部 44 对已核验）

| split | 对数 | f_fine | 契约检查 |
| --- | --- | --- | --- |
| `manifests_v0/train` | 12 | {1,2} | 全部 `shared_cells_sum`；`spot_of_cell_fine` 长度 = N 且 0≤idx<M；`n_cells_fine.sum()==N`；parent 与 cKDTree 反推 **0 处不一致** |
| `manifests_v0/val` | 8 | {1,2} | 同上 |
| `manifests_v0/test_locked` | 12 | {4,8} | 同上（本轮不用于挑配置） |
| `manifests_shift_v0/shift_val` | 12 | {4,8} | 同上；N∈{256,512,1024}，M_fine 17–153，M_coarse 6–54 |

结论：**首版可以直接对全部 N 个源细胞施加成员 NLL**，不存在裁剪导致成员不可见的情况，无需 partial/dustbin。
注意：训练实际 `f_fine ∈ {1,2}`（配置写 `train_factor_levels: [1,2,4]` 但 manifest 里只有 1 和 2），`shift_val` 的 f4/f8 未混入训练；这一点按实际记录，不扩大生成器。

## 5. 梯度路径与截断反传（实测）

- `semi_uot` 全程 torch（`logsumexp`/`exp`），**原生支持 autograd**，无需替换求解器；无需平衡 Sinkhorn、无需行 softmax。
- 实测：对 `cost` 求 `-(log(N*pi[:,0])).mean()` 反传，`cost.grad` 全部有限，absmax 0.167、mean 9.1e-5；单次 200 迭代的前向+反传 0.22 s、峰值显存 0.251 GB（N=1024, M=153）。可行。
- `model.geometry.projection_targets` 内部 `.detach()`；`normalize_aggregation_gradient(first_order=True)` detach；P3 的 `plan_objective` 用 `float(e.detach())`，回溯是硬分支、非可微。
- **截断设计**：P5 训练时前 `rounds-1` 轮整体在 `torch.no_grad()` 下运行（修正量作为普通张量参与学生自身 rollout），仅最后一轮的细尺度 `semi_uot` 保留计算图；几何拟合与回溯判据对该轮计划 `.detach()`。只有最后一轮的 `delta_C` 收到梯度，明确标为截断反传，不声称原 P3 全局目标单调下降。
- `L_corr` 用最终混合计划的 `log(N*pi_final[i,true_i])`（逐元素 log，不是 softmax，也不是 OT 的 logpi）。

## 6. 回溯目标与修正代价的插入位置

P3 接受/回溯目标（`plan_objective`，`p3_inference.py` L282–308）：
```
E = w_fine*(dev_f + lam_geo*geo_f) + w_coarse*(dev_c + lam_geo*geo_c)
  + lam_consistency*JS(pi_c, P_f R) + lam_trust*KL(pi_f||P0_plan)
  + lam_reg*||theta-theta0||²/D²
```
其中 `geo = (pi*C_geo).sum()`、`KL` 与 `JS` 都在 **plan 尺度**。回溯：`eta=1`，候选 `(theta,pi_f,pi_c)` 线性插值，`E_cand <= E_cur` 则接受，否则 `eta*=0.5`，最多 3 次；无论是否接受都取最后一次候选。

**准确插入点**：`p3_inference.py` L325–328 的 `cost_f` 组装之后、L332 的 `semi_uot(cost_f, ...)` 之前：
```
cost_f = c_feat_f + lam_geo*c_geo_f + (alpha*g_f if t>0)
         + lam_trust*trust + lam_consistency*js_grad_f + delta_C_t
```
只改 **3 个细尺度 OT 调用**（多视图循环的每轮 fine 分支），不碰 `native_loop` 的 3 次 warm start、不碰 1 次 coarse 初始化、不碰 3 次 coarse 计划 → 总 OT 调用仍为 10，不新增调用。粗尺度计划与共享形变保持原 P3 路径。

**P5 独立路径的接受目标**（新增，不修改 P3 文件）：
```
E_p5(pi_f, pi_c, theta; delta_fixed)
  = E_p3(pi_f, pi_c, theta) + w_delta_obj * <delta_fixed, pi_f>
```
`delta_fixed` 是**本轮固定的**修正代价（`.detach()`），只进入当前轮次的接受判断；不跨状态重算，不用真值。取 `w_delta_obj = 1.0 = w_fine`，`delta_fixed ≡ 0` 时 `E_p5 ≡ E_p3`，回溯分支与插值完全一致 → 零修正逐位复现 P3。

## 7. 边状态与网络契约（实现前固定）

- 冻结特征取 `za = model.adapter(source_features)`、`zb = model.adapter(target_features)`（64 维、L2 归一、在 `no_grad` 下算），作为可观测的 `h_i / h_j`；不使用真值或 truth 成员。
- `h_bar_j = (pi.T@h_i)/(pi.sum(0)+1e-12)`（P=N·pi，比值等价）。
- `e_j = (Y_j - Y_hat_j)/sqrt(Y_hat_j+1)`，`Y_hat = count_observation(pi,X,Y)[0]`；固定截断 `clamp(-5,5)`；`residual_proj: Linear(351,16)`。**统计量不从数据拟合，只用固定常数**，避免额外的训练/测试统计口径不一致。
- `log(n_hat_j + 1e-3)`；`d_ij = ||warped_i - clamp(warped_i, box_j)|| / (2*median(fine_halfwidth))`。
- 边状态 `[N,M,210] = h_i(64) ⊕ h_j(64) ⊕ h_bar_j(64) ⊕ e_proj_j(16) ⊕ logcap_j(1) ⊕ d_ij(1)`；`edge_mlp: 210→64→64→1`，SiLU，**末层 weight/bias 零初始化**。
- `delta_C = alpha * eps_OT * tanh(head)`，`alpha=1.0`，`eps_OT=model.eps=0.05`；不做 OT 后 softmax。
- B0 `head_mode=none`（零张量）；B1 `bias`（只用 spot 状态：h_j, h_bar_j, e_proj_j, logcap, d 的列均值 → 输出 `b_j` 广播成列偏置，同样 `alpha*eps*tanh`）；B2 `edge_zerores`（完整边结构但 `e_proj_j` 置零）；B3 `edge`（完整）。B1/B2/B3 参数各自独立但都零初始化输出层。

## 8. 配置快照（P3 锁定值，来自 REPORT_P3.md / run_p3.py）

```yaml
p3_locked:
  rounds: 3
  w_fine: 1.0
  w_coarse: 0.1
  lam_geo: 1.0
  lam_consistency: 0.0
  lam_trust: 0.01
  lam_reg: 0.01
  max_backtracks: 3
  merge_factor: 2
  eta_init: 1.0            # DEFAULT_CFG 其余项
  feedback_clip: 5.0
model:
  epsilon: 0.05
  tau_target: 1.0
  inference_iterations: 200
  refinement_rounds: 3
  use_feedback_trained: false   # A0 ablation
  use_feedback_inference: true  # 显式覆盖
```
注意 `DEFAULT_CFG` 的默认值 `w_coarse=0.5, lam_consistency=0.1` **不是锁定值**，P5 必须显式覆盖，否则会偏离 P3 主表。

## 9. 独立组织测试盘点（本阶段的重要更正）

- 服务器 `outputs/p4_inputs/locked_tissue.jsonl` **不存在**（P4 报告据此写"无独立组织"）。但进一步盘点原始数据发现：
  - `~/xjj/3dot_data/original/Crossplatform/adata_seqFISH_mouse_E8.75.h5ad`：14,891 cells × **351 genes**，基因名与顺序和 s1_z2/s1_z5 **逐位相同**，`obsm['spatial']` 存在，X 为整数计数，obs 列 `embryo`（全为 `embryo2`）与 `celltype`，obs_names 为 `embryo2_Pos29_*_z2/z5`。
  - 与 `seqfish_s1_z2.h5ad` / `s1_z5.h5ad`（embryo1）的 obs_names 交集 **0**，坐标范围也完全不同（E8.75 约 [1474,1600]×[1556,1770] vs s1 约 [-2.5,2.5]×[-3.5,3.5]）。
  - 因此**存在生物学独立的胚胎原始数据**，且基因面板兼容冻结 PCA，理论上可用 `aggreg/data/build_manifest_shift.py`（`--label-key celltype`、复用 `manifests_v0/feature_pca.npz`）构造"同细胞聚合 + 已知形变 + 真实成员"的锁定测试集。
- 但：**本轮不构造、不评估**。理由（按附件）：锁定测试集只能在方法与配置锁定之后评估，且不能用于挑配置/阈值/checkpoint/常数；当前处于 pilot 阶段，配置尚未锁定。
- 缺少的文件与输入字段（若要闭合独立测试）：`outputs/p5_inputs/locked_tissue.jsonl`（逐对 `pair_id, dir, n_cells, f_fine, f_coarse, base_cell_ids_hash`）、配套 `observation.npz`（含 `coarse_xy/coarse_halfwidth/parent`）、`supervision.npz`（含 `gt/spot_of_cell_fine/n_cells_fine`）、`meta.json`（含 `diag`）、`source_counts.npz/fine_counts.npz`，以及 `split_registry.json` 记录 `slice_path=...E8.75.h5ad`、`frozen_pca_from=manifests_v0/feature_pca.npz`、与 z2 的身份零重叠审计。
- 其它候选：`STalign_Vizgen_S2R2/S2R3`（483 genes，面板不兼容）、`MOSTA_E16.5`（不同基因面板）、`DLPFC_Visium_*`（spot 级而非单细胞）、`E15.5 Stereo-seq s1/s2`（面板不兼容）。均不能直接复用冻结 A0 + 351 基因 PCA。
- 外部强基线 `same-information UOT＋TPS`：本阶段只核对了当前工程是 **affine** 几何后端（`AffineGeometry`），**TPS 基线接口未在本工程内找到、尚未执行**；如实标为未执行，不虚构。

## 10. 阻塞与未完成项（如实列出）

| 项 | 状态 |
| --- | --- |
| 服务器连接 / 数据 / 依赖 | **无阻塞**，已实测可用 |
| 可微 OT | 无需新增求解器，`semi_uot` 原生可微 |
| 真值成员契约 | 全部 44 对成立，无需 partial/dustbin |
| checkpoint `model_flags` | 旧 ckpt 缺字段；P5 将显式解析 + 显式记录覆盖，不静默猜测（非阻塞） |
| `locked_tissue.jsonl` | 文件不存在；本轮不构造、不评估 → **独立组织测试未完成** |
| TPS 外部基线 | 本工程内无接口，**未执行** |
| 训练样本量 | 仅 12 对（f_fine∈{1,2}），重复采样同一批任务不算新增独立样本 |
| 统计口径 | shift_val 12 任务 × 多 seed 是重复测量；z2/z5 同一切片不同 z 层，非独立组织 |

## 11. 阶段 A 结论

接口、尺度、真值映射、梯度路径、回溯目标和插入位置均已定位，无缺失依赖或数据阻塞。可以按计划进入阶段 B：新增模块（不覆盖 P0–P4），先做零修正复现与梯度/冻结/对齐检查，再进入阶段 C 四臂 pilot。

---

## 12. 阶段 B 执行记录（追加，2026-11-12）

新增文件（均为新文件，P0–P4 未改动）：
`aggreg/residual_cost.py`、`aggreg/p5_inference.py`、`configs/p5_cost.yaml`、`check_p5_zero.py`。
结果落在 `outputs/p5_cost/checks/stage_b.json`（服务器）与 `outputs/p5_cost/checks/stage_b_checkpoint.pt`。

### 真实失败与修复（如实记录）
1. **首次运行失败**：`ResidualCostHead` 留在 CPU，而观测在 CUDA → `linear` 报 `cpu and cuda:0`。修复：head `.to(device)`，并在训练/评测脚本中统一处理。
2. **第二次运行零修正未逐位复现**：`n_hat_coarse` 有 1 个元素差 1.9e-6，round 的 `js` 差约 2e-9。根因是 CUDA `index_add_` 的原子加在 P3 与 P5 各自独立调用间非确定，不是 P5 逻辑错误。修复：在检查/训练/评测入口设置 `CUBLAS_WORKSPACE_CONFIG=:4096:8` + `torch.use_deterministic_algorithms(True)`（已实测重复 `index_add_` 逐位相同）。**这个开关是 P5 复现的必要条件，必须写入运行说明。**
3. 修复后第三次运行全部通过。

### 通过项（实测数值）
| 检查 | 结果 |
| --- | --- |
| 零修正复现 P3 | train + val 两对，`pi / pi_coarse / theta / pred_xy_warp / pred_xy_transport / n_hat / n_hat_coarse` **逐位相等**（max_abs=0，bitwise_neq=0）；四项最终指标（warp nTRE、transport nTRE、对应准确率、容量 MAE）差值 **0.0**；容差按逐位精确（0）记录 |
| 计划有效性 | 行和最大误差 6.05e-9；列和均值误差见 json；全有限 |
| 可微 OT 前向一致性 | grad / no_grad 前向 max_abs = 0.0（未更换求解器） |
| 梯度链 | 首步 nll=0.4682、grad_norm=0.0090、末层 bias grad=1.7e-10>0、`grads_all_finite=True`；前层首步 grad=0（零初始化的正常现象），6 步后 `edge_mlp[0]` grad absmax=6.7e-5、`residual_proj` 2.3e-8 → 未误判为"无梯度" |
| 冻结 | A0 state_dict 哈希前后相同；所有冻结参数 grad 为 None 或 0 |
| parent 对齐 | train/val 两对的 cKDTree 反推 parent 与 `observation.npz::parent` 逐位一致 |
| 单点残差接口 | 扰动第 3 个 spot 的可观测残差后，该列 delta_C 变化 absmax 2.0e-5，其它列 0.0（**仅接口检查，非科学有效性证据**） |
| checkpoint | 必需字段齐全、state_dict 重载逐位一致、未知 `head_mode` 被拒绝；显式 `model_flags` 记录 `use_feedback_trained=False / use_feedback_inference=True` |

### 实现决策（与阶段 A 设计一致）
- 只在 3 个细尺度 OT 调用前加 `delta_C`；warm start / coarse 初始化 / coarse 计划不变，仍 10 次 OT。
- 接受目标 `E_p5 = E_p3 + w_delta_obj*<delta_fixed, pi_f>`，`delta_fixed` 本轮 detach；零修正时 `E_p5 ≡ E_p3`。
- 截断反传：前 `rounds-1` 轮整体 `no_grad`，仅最后一轮细 OT 保留图；几何拟合与回溯用 detach 后的计划。
- 边状态 210 维、spot 状态 146 维；残差 G=351→16；`delta_C = 1.0*0.05*tanh(head)`；输出层零初始化。
- 固定常数 `residual_clip=5.0`、`w_delta_obj=1.0`，**没有从任何数据拟合统计量**。

### 阶段 B 遗留
- `check_p5_zero.py` 的梯度演示只跑了 6 步、单对任务，属于机制自检，不是训练结果。
- 独立组织锁定测试仍未构造/评估（见第 9 节）。

---

## 13. 阶段 C 执行记录（追加，2026-11-12）

新增文件：`train_p5_cost.py`、`eval_p5.py`、`scripts/run_p5_pilot.sh`、`check_p5_plandiff.py`、`analyze_p5.py`、`analyze_p5_strata.py`。
完整命令见 `outputs/p5_cost/pilot/seed0/commands.txt`；日志 `outputs/p5_cost/pilot/driver.log`（首次，含失败）、`driver2.log`（续跑）、`seed0/pilot.log`（结尾 `=== pilot finished 2026-11-12T14:46:12+0800 ===`）。

### 实际运行
- 服务器 `~/xjj/aggsweep_work/venv/bin/python`，CUDA；`CUBLAS_WORKSPACE_CONFIG=:4096:8` + `torch.use_deterministic_algorithms(True)`。
- 四臂**全部走完整 P3 日程**：10 次 OT/对、200 Sinkhorn iterations，未混入 P4 压缩日程或常数均值配置。
- B0 不训练（`head_mode=none`）。B1 900 步早停（连续 5 次验证无改善），best step 400；B2 1000 步、B3 1000 步，均 `reached step cap`，best = last = 1000。B1 的 `last.pt`（step 900）未评测；只评测各臂 best。
- 训练 12 对 `manifests_v0/train.jsonl`（实际 `f_fine∈{1,2}`），验证 12 对 `manifests_shift_v0/shift_val.jsonl`（`f_fine∈{4,8}`），采样顺序 `(step*7+seed) % 12`，B1–B3 同序列同预算。
- 全部文本产物已取回本地；**`.pt` checkpoint 只保留在服务器**，未复制回本地。

### 真实失败与修复（补充）
1. 首次 driver 在 B1 训练完成后崩溃：`ValueError: P5 checkpoint missing fields ['manifest_hash']; refusing to guess`。原因 `eval_p5.py::load_head` 期望 `manifest_hash`，而 `train_p5_cost.py` 写入 `train_manifest_hash` / `val_manifest_hash`。修复必需字段清单；`run_p5_pilot.sh` 增加幂等续跑（已有 `last.pt` 则复用，避免 B1 重训），用 `driver2.log` 续跑 B1 eval + B2/B3 train+eval。原始 `driver.log` 保留未删。
2. 结果取回时 `OSError: TarFile is closed`（`with tarfile.open` 退出后又调 `getnames()`）；文件实际已成功提取，经 `ls` 验证完整，无数据丢失。

### 关键结果（seed0，12 对；详见 REPORT_P5_COST.md）
| 臂 | NLL | warp | transport | acc | δ_C 逐边 std |
| --- | ---: | ---: | ---: | ---: | ---: |
| B0 | 1.44630 | 0.02195 | 0.02158 | 0.7903 | 0.0 |
| B1 | 1.42399 | 0.02161 | 0.02115 | 0.8007 | 0.02544 |
| B2 | 1.28822 | 0.01885 | 0.01800 | 0.8133 | 0.03675 |
| B3 | 1.36231 | 0.02055 | 0.01992 | 0.8057 | 0.04181 |

- B3−B0：NLL −0.08399（12/12）、warp −0.00140（12/12）、transport −0.00167（12/12，相对 −7.73%）、acc +0.01538（9/12 升、3/12 降）→ **部分 (a) 阈值通过**。
- B3−B2：NLL +0.07408、warp +0.00170、transport +0.00191、acc −0.00765，**四项全部 0/12 优于 B2** → **部分 (b) 未通过**。
- `check_p5_plandiff.py`：B1 列内 std 恒为 0（纯列偏置，计划 max_abs 4.90e-4）；B2 / B3 列内 std 0.02747 / 0.02454，计划 max_abs 7.27e-4 / 6.45e-4，确有真实逐边变化。
- 冻结容量头 MAE 四臂恒为 3.6801；计划隐含容量 MAE：B0 2.4701、B1 2.3579、B2 2.4408、B3 2.4979（B3 9/12 变差）。
- 分层：B3 在 `f4-8` 上 acc +0.0265 接近 B2 +0.0273，在 `f8-16` 上只有 +0.0042（B2 +0.0187）；相对 B0 变差的 3 个任务全部是 `f8-16/k1`。仅 `n256` 分层 B3 略优于 B2。
- δ_C 饱和比例 B1 0.0630 / B2 0.6744 / B3 0.7647，`absmax=0.05=alpha*eps_OT`；B3 更饱和却更差。

### 阶段 D 判定（未执行）
- 完整预先判据 = (a) 相对 B0 的工程阈值 ∧ (b) 相对 B1/B2 的优势（附件 L93–95「无法优于 B1/B2，则停止扩展训练」）。
- `p5_pilot_analysis.json::continue_rule.continue_to_stage_D=true` **只编码 (a)**，不是完整判定。
- `analyze_p5_strata.py` → `p5_strata_and_verdict.json`：`part_a_met=true, part_b_met=false, full_rule_met=false, stage_D_executed=false, best_arm_on_primary_metric=b2, frozen_capacity_head_unchanged=true`。
- **决定：不扩展 seed1/2，保留完整负结果，生产基线保持 P3。** 不换 loss、不扩网络、不改数据划分、不静默改用 B2 继续训练。

### 阶段 C 遗留 / 未完成
- 独立组织锁定测试未构造/未评估；TPS 外部基线接口未找到、未执行；`test_locked` 未评测；无跨 seed 稳定性结论。
- 只有 1 个组织（embryo1 s1）、1 个 seed（seed0）；训练档 f1/2 与验证档 f4/8 存在分布偏移；12 任务共享源细胞池，属重复测量，不得称独立泛化。
- B2 虽为最强臂，但缺少常数/随机 δ_C 对照，无法排除"计划锐化先验"解释；按协议不作为 P5 成功结论。
