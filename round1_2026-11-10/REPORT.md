# Round 1 报告：两个决定性问题（2026-11-10）

范围：seqFISH z2，rigid，seeds {0,1,2}，factors {1,4,8}。PASTE 用 preds/2026-11-09（canonical match 尺度）；
SLAT 用 round1 新 preds（scSLAT 0.3.0 + 质量先验包装器，第三方源码未改）。
所有 pred 均通过塌缩检查（0 个 COLLAPSED；std_ratio min 0.979，唯一位置 min 222）。
λ 主口径 = 0.3（预注册），敏感性 λ=1。SLAT 口径 = no-smooth（单元测试 (a)：与官方 spatial_match
无平滑路径逐位一致，mismatches=0/10128）。

## 结果表

| 问题 | 指标 | 方法/设定 | factor | 均值 | sd | 95% CI | 判据 | 结论 |
|---|---|---|---|---|---|---|---|---|
| Q1 | recovery (nTRE) | SLAT (U−O)/(U−R) | 8 | **−0.572** | 0.225 | seed [−0.824,−0.391]；cell [−0.674,−0.506] | 与 PASTE 同向且 ≥0.5 | **否** |
| Q1 | recovery (nTRE) | SLAT | 4 | −1.518 | 0.414 | seed [−1.796,−1.139]；cell [−1.733,−1.370] | — | — |
| Q1 | recovery (nTRE) | PASTE（同定义，对照） | 8 | +0.933 | 0.062 | seed [0.893,1.004]；cell [0.896,0.977] | — | 同向性不成立 |
| Q1 | recovery (nTRE) | PASTE | 4 | +1.200 | 0.069 | seed [1.136,1.273]；cell [1.171,1.235] | — | — |
| Q2 | Spearman(E1, n_cells) | E1 | 8 | **0.810** | 0.007 | t95 [0.791, 0.828]（跨 0.8） | ≥0.8 | 压线满足 |
| Q2 | Spearman(E1, n_cells) | E1 | 4 | 0.675 | 0.010 | — | — | <0.8 |
| Q2 | rel-L1(E1, n_cells) | E1 | 8 | 0.317 | 0.004 | — | — | — |
| Q2 | recovery_E1 (nTRE) | PASTE (U−E1)/(U−O) | 8 | **0.270** | 0.052 | seed [0.210,0.305]；cell [0.253,0.286] | ≥0.5 | **不满足** |
| Q2 | recovery_E1 (nTRE) | PASTE | 4 | 0.055 | 0.063 | seed [0.003,0.124]；cell [0.032,0.076] | — | — |

## 结论

- **问题 1：否。** SLAT recovery(f8) = −0.572（95% CI 不含 0，方向为负且三个 seed 一致：
  O 设定 nTRE 0.0555/0.0563/0.0668 全部差于 U 的 0.0443/0.0425/0.0450），与 PASTE（+0.933）
  **不同向**。λ 敏感性（λ=1）方向不变、更差（nTRE 0.20）。质量失配假设**不是跨方法现象**；
  SLAT 的退化不能用 B 侧质量先验修复。另标注：PASTE 与 SLAT 的 f8 recovery 差异远超两者 CI
  并集 → **定量不一致**（不是噪声）。
- **问题 2：部分。** E1 Spearman(f8) = 0.810 ≥ 0.8，但 95% CI [0.791, 0.828] 跨过 0.8（压线）；
  recovery_E1(f8) = 0.270 < 0.5。两判据只满足其一 → 按预设判据答"部分"。f4 上两项均不达标。

## 关键中间数字（nTRE，均值口径）

| 设定 | f4 | f8 | f1 |
|---|---|---|---|
| SLAT U | 0.0191±0.0002 | 0.0439±0.0013 | 0.0017 |
| SLAT O (λ=0.3) | 0.0339±0.0021 | 0.0595±0.0062 | 0.0110（qO≠qU，见下） |
| SLAT O (λ=1) | 未做（f4 无敏感性要求） | 0.1891±0.0247 | 同 U（λ 无效） |
| SLAT R（同分辨率） | 0.0090±0.0027 | 0.0164±0.0020 | =U |
| PASTE U / O / R / E1 | 见 recovery_per_seed.csv | 同 | — |

## λ 标定记录（规格 1c）

- U 设定下 q 均匀 → λ·log(1/N) 为常数 → **匹配与 λ 无关**（f1_rigid_s0 实测 λ∈{0,0.3,1}
  输出逐位相同，nTRE 均 0.00173）。"选 U 最接近 R 的 λ"在 f1 上退化，无法区分三个 λ。
- 预注册决定：主口径 λ=0.3（使先验项动态范围 ≈ 余弦项量级）；λ=1 仅作敏感性（规格 1e）。
  该决定不依赖 f4/f8 结果。
- 意外发现：f1 的 n_cells 并非全 1（unique = {1,2,3}，边缘网格效应），故 f1 的 O 设定有意义
  且同样变差（nTRE 0.0110 vs U 0.0017）——质量先验有害的证据从 f1 贯穿到 f8。
- f1 稳定性停止条件：|U−R|/R = 0%（U 与 R(f1) 为同一 run）→ 未触发。

## 停止条件检查

- 单元测试：全通过（修复后）。
- f1 U vs R 差异：0% < 50% ✓。
- seed 间 nTRE 变异/均值：最大约 14%（slat_O f8），未超过均值本身 ✓。

## 事件与排除记录

1. 单元测试 (a) 首次失败（10093/10128 错配）：scSLAT 官方 faiss 检索返回**按排名排序**的
   相似度（s[i,r]=第 r 名，o[i,r]=spot 编号），初版包装器误把排名当 spot 索引。修复为在排名
   空间加 λ·log(q[o[i,r]])。修复后 (a) 逐位一致。第三方源码未改。
2. same_f4/same_f8 组首次启动时 --runs-root 误传 runs/seqfish_z2（跨分辨率 run），与跨分辨率
   U 写同一 pred 路径。两组指标逐位一致（管线确定性）→ 覆盖无害；已用正确参数重跑 R
   （runs/seqfish_z2_same，输出名 slat_R，独立目录）。
3. 无 COLLAPSED run，无 run 被排除。PASTE 的 6+6 个 pred（U/O/E1 cross，R same）全部通过检查。

## 未核实项与不确定性来源

- seed 仅 3 个：seed-bootstrap CI（按 seed 重采样）自由度低，已同时报告按细胞 bootstrap CI；
  两者方向一致，但绝对宽度受 n=3 限制（规格标注"不可靠"级别）。
- SLAT 质量先验只有一种实现（score = cos + λ·log q，argmax 匹配）；其他注入方式（如 OT 边际
  约束、复制 spot）未测试，"SLAT 无法受益于质量先验"的结论限于本实现。
- R 的定义采用"同倍数同分辨率"（规格 1d 的 recovery 公式与"R 只在 factor 4、8 上需要同分辨率
  对照"一句）；若按 1a 括号中字面"f1 单细胞"定义，PASTE recovery(f8)=0.40、SLAT 分母
  (U−R) 会不同，但 **SLAT 的 O−U < 0 不依赖 R 的定义**——问题 1 的"否"对此稳健。
- E1 Spearman 压线（CI 跨 0.8），不能排除真实值略低于 0.8。
- λ=0.3/1 之外未扫更多值；官方平滑口径未做（规格排除）。

## 产物

- round1_2026-11-10/round1_slat.py（包装器+单元测试+sidecar）、round1_e1.py、round1_analysis.py
- round1_2026-11-10/preds/seqfish_z2{,_same}/（24+6 个 pred 与 sidecar，本地副本）
- round1_2026-11-10/paste/（PASTE U/O/E1/R pred 本地副本，源自 preds/2026-11-09）
- round1_2026-11-10/e1_accuracy.csv、recovery_per_seed.csv、qc_round1.csv、recovery_report.json
- 服务器：~/xjj/aggsweep_work/preds/round1_2026-11-10/、logs/r1_*.log
