# P5 报告：聚合残差驱动的细胞—spot 对应代价修正

日期：2026-11-12
工程：本地 `C:/Users/Lenovo/WorkBuddy/空间转录/agg_consistent_reg/`；服务器 `~/xjj/agg_consistent_reg/`
协议：`AggReg_P5_WorkBuddy_Prompt.txt`；配置快照 `configs/p5_cost.yaml`（**pilot 运行前锁定，全程未调参**）

---

## 0. 执行状态速览（先区分清楚）

| 类别 | 内容 |
| --- | --- |
| **已执行且通过** | 阶段 A 只读核查；阶段 B 零修正逐位复现 P3、梯度链/冻结/parent/checkpoint 检查；阶段 C seed0 的 B0/B1/B2/B3 四臂完整 P3 日程评测；计划差异诊断；分层与配对分析 |
| **已执行但失败并修复** | 阶段 B 的 CPU/CUDA 设备错、CUDA `index_add_` 非确定性；阶段 C 首次 driver 的 checkpoint 字段错并中断续跑；结果取回时的 tar 关闭后打印错（详见 §8）。均有日志，未改写结果 |
| **已执行，结果判定为负** | B3（完整聚合残差驱动模块）**未优于简化对照 B2**，阶段 D 因此停止；这是本轮核心负结果 |
| **按协议主动不执行** | 阶段 D（seed1/2 扩展）；`test_locked` 评测；独立组织锁定测试；TPS 外部强基线 |
| **建议（未执行）** | 见 §10；本轮不自动加模块、不换 loss、不扩网络、不改数据划分 |

**一句话结论**：B3 相对底座 B0 确有改善，但**改善未超过不含聚合残差的 B2**；聚合残差输入在 pilot 中没有带来额外收益，反而更差。按预先固定的停止条件，**不进入阶段 D**，保留完整负结果，生产基线仍为 P3。

---

## 1. 协议与工程边界（本轮没有改的东西）

- 冻结 A0（编码器 / 匹配器 / 容量头 / 仿射几何），只训练新增 `ResidualCostHead`；实测冻结参数哈希前后相同，冻结容量头 MAE 四臂完全一致（3.6801）。
- P3 锁定配置保持：`rounds=3, w_fine=1.0, w_coarse=0.1, lam_geo=1.0, lam_consistency=0.0, lam_trust=0.01, lam_reg=0.01, max_backtracks=3, merge_factor=2`（`DEFAULT_CFG` 的 `w_coarse=0.5 / lam_consistency=0.1` 被显式覆盖）。
- 只在 3 个已有细尺度 OT 调用前插入 `delta_C`；warm start / coarse 初始化 / coarse 计划不变，**总 OT 调用仍为 10，200 Sinkhorn iterations，四臂完全相同预算**。
- 尺度契约：`Pi` 行和 `1/N`，`P=N*Pi` 行和 1，OT 后无额外 softmax；`Y_hat = P.T@X`（复用 `count_observation`，`eta=1, beta=0`，无捕获效率/背景项）；粗层 `Y_c=R^T Y_f`、`n_hat_c=R^T n_hat`。
- 接受目标 `E_p5 = E_p3 + w_delta_obj*<delta_fixed, pi_f>`，`delta_fixed` 本轮 detach；`w_delta_obj=1.0`；零修正时 `E_p5 ≡ E_p3`。
- 截断反传：前 `rounds-1` 轮 `no_grad`，仅最后一轮细尺度 `semi_uot` 保留计算图；几何拟合与回溯用 detached plan。**不声称原 P3 全局目标单调下降**。
- 训练：12 对 `manifests_v0/train.jsonl`（实际 `f_fine∈{1,2}`），验证：`manifests_shift_v0/shift_val.jsonl` 12 对（`f_fine∈{4,8}`），AdamW `lr=1e-4`，`max_steps=1000`，每 100 步验证，连续 5 次无改善早停；`lambda_agg=0.05, lambda_delta=0.001, lambda_warp=0`。
- 选模：主指标 `val_member_nll_mean`，warp 相对 B0 恶化 >2% 取消资格；保存 best/last；**未用 `test_locked` / locked tissue 选模**。

> 注意口径：附件与 `REPORT_P3.md` 的 P3 A0 开发集数值（`warp 0.0215 / transport 0.0210 / acc 0.792`）是 **12 对 × 3 checkpoint seeds** 的平均；本报告 B0 是 **seed0 单 seed**（0.02195 / 0.02158 / 0.7903），两组数值不可直接相减比较。

---

## 2. 阶段 A / B 结果（已闭合，详见 `P5_IMPLEMENTATION_NOTES.md`）

- **阶段 A**：接口、尺度、真值成员映射、梯度路径、回溯目标、插入位置全部定位；服务器连接/依赖/冻结 checkpoint/数据契约**无阻塞**。`semi_uot` 为 log-domain 纯 torch，原生可微，未更换求解器。
- **阶段 B**（`outputs/p5_cost/checks/stage_b.json`，`summary` 全为 true）：
  - 零修正时 train + val 两对的 `pi / pi_coarse / theta / pred_xy_warp / pred_xy_transport / n_hat / n_hat_coarse` **逐位相等**（max_abs=0，bitwise_neq=0），四项最终指标差 **0.0**；容差按逐位精确记录。
  - grad / no_grad 的 OT 前向 max_abs=0.0；行和最大误差 `6.05e-9`；全有限。
  - 梯度链首步 `nll=0.4682`、`grad_norm=0.0090`、末层 bias grad `1.7e-10>0`、全部有限；前层首步 grad=0（零初始化正常现象），6 步后 `edge_mlp[0]` `6.7e-5`、`residual_proj` `2.3e-8`，**未误判为无梯度**。
  - A0 state_dict 哈希前后相同；parent 与 `observation.npz::parent` 逐位一致；单点残差扰动只改变对应列（absmax `2.0e-5`，其它列 0，**仅接口检查**）；checkpoint 必需字段齐全、重载一致、未知 `head_mode` 被拒绝，显式 `model_flags`。
  - **复现必要条件**：`CUBLAS_WORKSPACE_CONFIG=:4096:8` + `torch.use_deterministic_algorithms(True)`，否则 CUDA `index_add_` 原子加使 P3/P5 独立调用间出现 `~1.9e-6` 差异。

---

## 3. 阶段 C 主表（seed0，shift_val 12 对，各臂 best checkpoint）

| 臂 | head_mode | val 成员 NLL | warp nTRE | transport nTRE | 对应 acc | acc vs B0 | plan 有效列 | 冻结容量 MAE | 计划隐含容量 MAE | δ_C 逐边 std | δ_C 饱和比例 | best step |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **B0** | `none` | 1.44630 | 0.02195 | 0.02158 | 0.7903 | — | 16.80 | 3.6801 | 2.4701 | 0.0 | 0.0 | 不训练 |
| **B1** | `bias` | 1.42399 | 0.02161 | 0.02115 | 0.8007 | +0.01042 | 16.64 | 3.6801 | 2.3579 | 0.02544 | 0.0630 | 400 |
| **B2** | `edge_zerores` | **1.28822** | **0.01885** | **0.01800** | **0.8133** | **+0.02303** | 12.77 | 3.6801 | 2.4408 | 0.03675 | 0.6744 | 1000 |
| **B3** | `edge` | 1.36231 | 0.02055 | 0.01992 | 0.8057 | +0.01538 | 14.38 | 3.6801 | 2.4979 | 0.04181 | 0.7647 | 1000 |

训练停机原因（真实记录）：B1 900 步早停（连续 5 次验证无改善），best step 400；B2 / B3 跑满 1000 步，best = last（step 1000）。B1 的 `last.pt`（step 900）**未评测**；B2/B3 的 best 即 last。

### 配对统计（n=12，配对 t 检验）

| 对比 | NLL Δ | warp Δ | transport Δ | acc Δ |
| --- | ---: | ---: | ---: | ---: |
| B1−B0 | −0.02231 (11/12) | −0.00034 (11/12) | −0.00043 (11/12) | +0.01042 (11/12) |
| B2−B0 | −0.15808 (12/12, p=5.2e−4) | −0.00310 (12/12, p=3.3e−5) | −0.00358 (12/12, p=1.5e−4) | +0.02303 (12/12, p=6.8e−4) |
| B3−B0 | −0.08399 (12/12, p=2.3e−3) | −0.00140 (12/12, p=8.1e−4) | −0.00167 (12/12, p=9.6e−4) | +0.01538 (9/12 升、3/12 降, p=6.7e−3) |
| B3−B1 | −0.06168 (12/12) | −0.00105 (11/12) | −0.00124 (10/12) | +0.00496 (8/12) |
| **B3−B2** | **+0.07408 (0/12)** | **+0.00170 (0/12)** | **+0.00191 (0/12)** | **−0.00765 (B3 在 9/12 更低)** |

---

## 4. 直接回答附件的 5 个问题

### Q1. B3 是否改善了对应计划？具体幅度是多少？

**是，相对底座 B0 有改善，但幅度小于 B2。**

- 对应准确率 `0.7903 → 0.8057`，**+0.01538（+1.54 个百分点）**，12 对中 9 对升、3 对降。
- 主指标 val 成员 NLL `1.44630 → 1.36231`，**−0.08399**（12/12 改善，配对 t=−3.95，p=0.0023）。
- transport nTRE `0.02158 → 0.01992`，**−0.00167（相对下降 7.73%）**；warp nTRE `0.02195 → 0.02055`，**−0.00140（相对改善 6.36%）**，均 12/12 改善。
- 计划确实被改变，不是数值噪声：`check_p5_plandiff.py` 显示 B3 相对 B0 最终细计划 `max_abs=6.45e-4`、`mean_abs=5.06e-6`，`delta_C` 列内 std 均值 `0.02454`（真实逐边变化，而非列偏置）。
- 但需注意：计划有效列数 `16.80 → 14.38`，即计划变尖锐；`delta_C` 饱和比例高达 **0.7647**，`absmax=0.05` 已到 `alpha*eps_OT` 的 tanh 上界。B3 的大部分边修正接近 ±eps 的二值化偏置，**不能把"计划变了"等同于"学到了局部自适应语义"**。

### Q2. 改善是否超过列偏置 B1 和不含聚合残差的 B2？

**超过 B1，但没有超过 B2；B2 反而是四臂最强。**

- 对 B1：B3 在 NLL（−0.06168, 12/12）、warp（−0.00105, 11/12）、transport（−0.00124, 10/12）上更好，acc +0.00496（8/12）。B1 被 `check_p5_plandiff.py` 证实为**纯列偏置**（12 对 `delta_C_within_col_std=0.0`），计划改动 `max_abs=4.90e-4`，收益最小，符合"只是容量偏好重调"的预期。
- 对 B2：**B3 在全部四个指标上都更差，且是 12/12 一致更差**——NLL +0.07408、warp +0.00170、transport +0.00191、acc −0.00765（B3 在 9/12 任务准确率更低）。B2 = 完整边网络但**聚合残差输入置零**，其余输入、参数量（36,994）、监督、训练预算与 B3 完全一致。
- 因此两类学习修正（B2/B3）都能改善对应计划，但**把聚合残差 `e_j` 接进边状态没有产生增量收益，反而系统性变差**。这直接否定了 P5 的核心假设。

### Q3. warp 与计划是同步改善还是存在取舍？

**相对 B0 主要是同步改善；但存在一处明确的次要取舍，且正好落在 B3 的劣势侧。**

- 同步侧：B3 的 warp 与 transport 在 12/12 任务上同时下降，acc 同步上升（9/12）；B2 更是四项 12/12 全改善。**没有出现"对应准确率换形变变差"的全局权衡**，warp guard（相对 B0 恶化 ≤2%）四臂全部通过（B3 实际是改善 6.36%）。
- 取舍侧：**计划隐含容量误差**。`capacity_mae_from_plan`：B0 2.4701 → B1 2.3579（12/12 改善）、B2 2.4408（12/12 改善）、**B3 2.4979（9/12 变差，+0.02774，p=0.112，未达显著）**。也就是说 B3 改善对应/形变的同时，轻微牺牲了计划隐含的容量一致性；冻结容量头 MAE 本身按契约恒为 3.6801 未变。
- 另需区分：计划有效列数下降（B0 16.80 → B2 12.77 / B3 14.38）是"计划变尖锐"的伴随现象，不能单列为收益或代价。

### Q4. 哪些组织、聚合档、任务和 seed 有效或失败？

- **组织 / 切片**：只有 **seqFISH embryo1 s1** 一个组织。训练 `s1_z2`、开发 `s1_z5` 是**同一切片不同光学 z 层**，不是独立组织；本轮**没有任何独立组织测试**。所有结论都只是开发集内结论，不能称独立泛化。
- **seed**：只有 **seed0**。阶段 D 未执行，因此**没有 seed1/2 结果，无法判断跨 seed 稳定性**；任何"稳定改善"的说法都不成立。
- **聚合档（acc Δ vs B0，各 6 个任务）**：
  | 档 | B1 | B2 | B3 | B3−B2 |
  | --- | ---: | ---: | ---: | ---: |
  | `f4-8` | +0.0096 | +0.0273 | **+0.0265** | −0.0008 |
  | `f8-16` | +0.0112 | **+0.0187** | +0.0042 | −0.0145 |
  B3 只在低聚合档 `f4-8` 接近 B2；在更高聚合 `f8-16` 上几乎无增益且显著落后 B2。
- **源细胞数 N（acc Δ vs B0，各 4 个任务）**：`n1024` B2 +0.0320 / B3 +0.0178（B3−B2 −0.0142）；`n512` B2 +0.0244 / B3 +0.0137（−0.0107）；`n256` B2 +0.0127 / B3 +0.0146（**+0.0020，唯一 B3 略优的分层**）。
- **逐任务失败点**：B3 相对 B0 对应准确率变差的 3 个任务全部是 `f8-16 / k1`——`shift_n1024_f8-16_k1_p0004` (−0.00488)、`shift_n512_f8-16_k1_p0008` (−0.00195)、`shift_n256_f8-16_k1_p0012` (−0.00391)。B3 优于 B2 的 3 个任务全部是 `f4-8`（`p0009, p0011, p0005`），其中 2 个是 `n256`。
- **B2 有效范围**：12/12 任务在 NLL / warp / transport / acc 四项上全部优于 B0，是唯一没有失败任务的臂。
- **统计口径**：12 个任务 × 多 seed 属重复测量，任务共享同一组织与源细胞池；报告的是逐任务均值与配对差异。**不能用很小的 p 值替代效应量，也不能把 seed 当独立生物重复**。

### Q5. 当前证据支持完整新模块、支持简化模型，还是应停止该学习支线并保留 P3？

**结论：不支持完整新模块（B3）；按预先固定的规则应停止这条学习支线、保留 P3；"简化模型 B2 更好"只是一个需要在新协议下重新验证的观察，不能改写为本轮 P5 的成功。**

1. **不支持 B3**：核心创新项（聚合残差驱动的边代价）被自身的消融对照 B2 在 12/12 任务上全面击败。按附件"无法优于 B1/B2，则停止扩展训练，保留完整负结果"，这就是负结果。
2. **B2 是开发集最强臂，但证据很弱且不构成 P5 贡献**：B2 是"不含聚合残差的通用边网络"，其收益可能来自**计划整体锐化**（有效列数 16.80→12.77、δ_C 饱和 0.6744）而非可解释的对应语义；只有单 seed、12 个共享源细胞的任务、训练档 f1/2 与验证档 f4/8 存在分布偏移。没有常数 δ_C / 随机 δ_C 对照，无法区分"学到了东西"与"加了个锐化先验"。
3. **按协议动作**：阶段 D 不执行，不扩 seed、不换 loss、不扩网络、不改数据划分、不偷偷换成 B2 继续训练。生产基线保持 P3（或 P4 报告中的轻量工程结论），P5 作为**已记录的负结果**归档。若日后要追 B2，应作为**新假设、新预注册实验**从头设计，而不是 P5 的延续。

---

## 5. 阶段 D 判定（明确记录：未执行）

`configs/p5_cost.yaml::pilot_continue_rule` 与附件 L93–95 共同构成**预先固定**的完整判据，两部分必须同时成立：

| 部分 | 内容 | 实测 | 结果 |
| --- | --- | --- | --- |
| (a) 相对 B0 的工程阈值 | acc ≥ +1pp **或** transport 相对下降 ≥3%，且 warp 不恶化 >2% | acc +1.54pp；transport 相对下降 7.73%；warp 相对改善 6.36% | **通过** |
| (b) 相对简化对照 | B3 必须优于 B1 **且** B2；"无法优于 B1/B2，则停止扩展训练" | 优于 B1；**未优于 B2**（主指标 +0.07408，0/12） | **未通过** |
| **完整判据** | (a) ∧ (b) | — | **未通过 → 不进入阶段 D** |

> **重要口径说明**：`p5_pilot_analysis.json::continue_rule.continue_to_stage_D = true` 只编码了部分 (a)，**不是完整协议判定，不得据此扩训**。完整判定由 `analyze_p5_strata.py` 生成于 `p5_strata_and_verdict.json`：`part_a_met=true, part_b_met=false, full_rule_met=false, stage_D_executed=false`。

因此：**seed1/seed2 未运行；没有跨 seed 稳定性结论**；负结果按原样保留。

---

## 6. 机制诊断（不是有效性证据）

- **B1 确为纯列偏置**：12 对 `delta_C_within_col_std=0.0`；但计划仍有 `max_abs=4.90e-4` 的小改动，说明列软约束下 `b_j` 并非理论上完全无效，只是收益极小（acc +1.04pp）。
- **B2 / B3 都有真实逐边变化**：列内 std 均值 0.02747 / 0.02454；最终细计划 max_abs 7.27e-4 / 6.45e-4。
- **δ_C 高度饱和**：B1 0.0630、B2 0.6744、B3 0.7647，`absmax=0.05 = alpha*eps_OT`。B3 饱和更严重却结果更差；残差输入更像是把网络推向 tanh 边界的额外激励，而非提供有效判别信号。
- **冻结容量头不变**（3.6801 四臂一致），符合"冻结 ≠ 切断计算图"的契约；计划隐含容量误差出现分化（§4 Q3）。
- B3 训练曲线在 step 200→400 出现一次 NLL 回弹（1.4244 → 1.4393，两次 `eligible=false`），之后才恢复单调下降；B2 全程单调改善。这也与"残差输入带来更难优化的信号"一致，但**只是观察，未做因果验证**。

---

## 7. 统计口径与限制（不得越界表述）

- 12 个 `shift_val` 任务、同一组织、共享源细胞池；`k0/k1` 是同一任务的两个重复，**不是独立生物重复**。
- 训练任务 `f_fine∈{1,2}`、验证 `f_fine∈{4,8}`，存在分布偏移；训练仅 12 对，重复采样不算新增独立样本（附件已要求如实记录）。
- 单 checkpoint seed（seed0）；未做 seed 内汇总再给任务级差异的跨 seed 分析（阶段 D 未执行）。
- 配对 p 值只是描述量，不替代效应量；开发集结果**不得称独立泛化**。
- `test_locked` 未用于选模，也未评测；锁定组织测试未构造/未评估。

---

## 8. 真实失败与修复（保留日志，不改写结果）

| # | 阶段 | 现象 | 处理 |
| --- | --- | --- | --- |
| 1 | P4（历史） | `ModuleNotFoundError: scipy` | 改用 `~/xjj/aggsweep_work/venv/bin/python`（scipy 1.18.1 / torch 2.7.1+cu126） |
| 2 | P4（历史） | `can't convert cuda:0 device type tensor to numpy` | `eval_p4.py` 统一 `.detach().cpu()` |
| 3 | P4（历史） | 门控在 CPU、模型在 CUDA | `gate.to(next(model.parameters()).device)` |
| 4 | P5 阶段 B | `ResidualCostHead` 留 CPU → `linear` 报 `cpu and cuda:0` | head `.to(device)`，训练/评测脚本统一 |
| 5 | P5 阶段 B | 零修正未逐位复现（`n_hat_coarse` 差 `1.9e-6`、`js` 差约 `1e-9`） | 根因是 CUDA `index_add_` 原子加非确定；加 `CUBLAS_WORKSPACE_CONFIG=:4096:8` + `torch.use_deterministic_algorithms(True)`，之后逐位复现。**此开关是 P5 复现的必要条件** |
| 6 | P5 阶段 C 首次 driver | B1 训练完成后 `b1 eval` 崩：`ValueError: P5 checkpoint missing fields ['manifest_hash']; refusing to guess` | `eval_p5.py::load_head` 的必需字段改为 `train_manifest_hash` / `val_manifest_hash`；`scripts/run_p5_pilot.sh` 加幂等续跑（已有 `last.pt` 则复用，避免 B1 重训）；用 `driver2.log` 续跑 B1 eval + B2/B3 train+eval。原始 `driver.log` 保留 |
| 7 | 结果取回 | `OSError: TarFile is closed`（`with tarfile.open` 退出后又调 `getnames()`） | 文件已成功提取，经 `ls` 验证目录完整；删除临时 `_p5_fetch.txt`，**无数据丢失** |
| 8 | 多次工具通道 | `400 [PacRpcClient] request timed out` | 恢复检查而非重跑已完成训练 |

---

## 9. 未执行 / 未完成项（明确列出，不得写成已完成）

| 项 | 状态 | 具体缺口 |
| --- | --- | --- |
| 阶段 D（seed1/2） | **按协议主动不执行** | B3 未优于 B2；无跨 seed 稳定性结论 |
| `test_locked` 评测 | 未执行 | 协议规定仅方法与配置锁定后评估；本轮配置未锁定 |
| 独立组织测试 | **未完成** | `outputs/p4_inputs/locked_tissue.jsonl` 不存在；`outputs/p5_inputs/locked_tissue.jsonl` 未构造。原始候选 `~/xjj/3dot_data/original/Crossplatform/adata_seqFISH_mouse_E8.75.h5ad`（embryo2，14,891 cells × 351 genes，与 s1 obs_names 交集 0，基因面板兼容冻结 PCA）**已盘点但未构建、未评估**；需 `observation.npz`（`coarse_xy/coarse_halfwidth/parent`）、`supervision.npz`、`meta.json`、`split_registry.json` 及身份零重叠审计 |
| TPS / same-information UOT＋TPS 外部强基线 | **未执行** | 本工程几何后端为 affine `AffineGeometry`；工程内**未找到 TPS 基线接口**，未虚构 |
| B1 `last.pt` 评测 | 未执行 | 只评测了各臂 best；B2/B3 的 best 即 last |
| P4 门控扩展 / A0 重训 | 按指令不做 | 本轮唯一新学习对象是对应代价 |
| 数据生成器扩容、partial/dustbin、跨尺度 JS、教师蒸馏、方差正则 | 按协议不做 | 附件明确禁止自动加模块 |

其它候选独立数据（`STalign_Vizgen_S2R2/S2R3` 483 genes、`MOSTA_E16.5`、`DLPFC_Visium_*`、`E15.5 Stereo-seq`）基因面板与冻结 A0 + 351 基因 PCA 不兼容，不能直接复用。

---

## 10. 建议（**未执行**，供后续单独立项，不属本轮交付）

1. 若要追 B2，应作为**新预注册实验**：假设改为"通用边代价修正（无残差输入）"，并先加常数 δ_C / 随机 δ_C / 纯锐化对照，确认收益不是计划锐化先验。
2. 闭合独立组织测试：按 §9 的文件清单构建 embryo2 锁定集，含身份零重叠审计；方法与配置全部锁定后只评一次。
3. 核对并实现 `same-information UOT＋TPS` 外部基线，明确依赖与可用性。
4. 若继续学习支线，先把训练/验证聚合档不一致（f1/2 vs f4/8）与 12 对样本量作为首要限制处理，而不是继续加网络容量。

---

## 11. 产物清单与复现

**新增代码 / 配置**（均为新文件，P0–P4 未改动）：
`aggreg/residual_cost.py`、`aggreg/p5_inference.py`、`train_p5_cost.py`、`eval_p5.py`、`check_p5_zero.py`、`check_p5_plandiff.py`、`analyze_p5.py`、`analyze_p5_strata.py`、`configs/p5_cost.yaml`、`scripts/run_p5_pilot.sh`、`P5_IMPLEMENTATION_NOTES.md`、`REPORT_P5_COST.md`。

**结果目录**：
- `outputs/p5_cost/checks/`：`stage_b.json`、`plan_diffs.json`、`b0_smoke/`、`train_smoke/`。
- `outputs/p5_cost/pilot/seed0/`：`b0/`、`b1/{best.pt,last.pt,eval_best,summary.json,training_log.jsonl,train.log}`、`b2/`、`b3/`、`commands.txt`、`pilot.log`；`.pt` checkpoint **只保留在服务器**，本地未复制。
- `outputs/p5_cost/pilot/driver.log`（含真实失败）、`driver2.log`（续跑）。
- 本地分析：`p5_pilot_analysis.json`、`p5_strata_and_verdict.json`。

**复现（服务器，必须加确定性开关）**：
```bash
cd ~/xjj/agg_consistent_reg
PY=~/xjj/aggsweep_work/venv/bin/python
CUBLAS_WORKSPACE_CONFIG=:4096:8 $PY -u check_p5_zero.py
bash scripts/run_p5_pilot.sh          # 幂等：已有 last.pt 则不重训
$PY -u check_p5_plandiff.py
# 本地（只读取回的 CSV/JSON，不跑模型）
python analyze_p5.py --root outputs/p5_cost/pilot/seed0 --out p5_pilot_analysis.json
python analyze_p5_strata.py --root outputs/p5_cost/pilot/seed0 --out p5_strata_and_verdict.json
```

完整命令见 `outputs/p5_cost/pilot/seed0/commands.txt`；配置哈希 `config_hash=0db280a2b30c640e`、`checkpoint_hash=a1ab5bf4f5dd12d8`、`train_manifest_hash=800bbb0206ede384`、`val_manifest_hash=451e6e3f0fd4d0aa`，代码版本 md5 记在各 `summary.json::provenance.code_version`。所有四臂 `ot_calls=10`、`n_iterations=200`，未把不同 OT 调用数称为相同预算。
