# 阶段 0 报告：塌缩检查（2026-11-09）

## 判据是否满足

是。基础设施已建立，全部存量 pred 完成检查，MOSTA 的塌缩被明确标定。

## 检查规则（qc/collapse_check.py）

- `std_ratio = ||std(pred)|| / ||std(b_xy)||`；`std_ratio < 0.1` 或预测唯一位置数 `< 5` → **COLLAPSED**
- 若存在 `pi_<method>.npy`：`pi_dev = max|π − 1/(nA·nB)| / (1/(nA·nB))`；`pi_dev < 1e-3` → **UNIFORM**

## 结果（qc/collapse_report.csv）

| 数据集 | run 数 | pred 数 | COLLAPSED | UNIFORM | π 未保存 |
|---|---|---|---|---|---|
| seqfish_z2 | 24 | 204 | 0 | 0 | 204 |
| seqfish_z2_same | 24 | 48 | 0 | 0 | 48 |
| mosta_crop | 6 | 19 | **11** | 0 | 19 |

- mosta_crop 的 11 个 COLLAPSED 全部是 `paste` / `paste_mass`，std_ratio ≈ 1e-12，唯一位置数 = 1。
- 例外的 `f8_rigid_s1/paste` 未塌缩（std_ratio 1.000，2620 个唯一位置），但 nTRE=0.3129，仍属无效解 → **塌缩检查是必要条件而非充分条件**。
- `paste_emdfix`（probe2 产物，f8_rigid_s0，n=1）未塌缩，nTRE_med 0.0287，仅作附录证据，不进统计。

## π 检查

- 存量 pred 均未保存 π（当时适配器无此选项），故 `pi_status=not_saved`。
- 已通过 `probe_collapse.py` 对 `mosta_crop/f8_rigid_s0` 重算证实：π 逐元素 = 2.438e-08 = 1/(31452×1304)，相对偏差 0 → **UNIFORM**。
- 2026-11-09 起的新 pred 一律 `--save-pi`，π 检查自动生效。

## 依据的具体数字

- MOSTA PASTE 塌缩：nTRE_med 0.274–0.313（identity 0.063、ceiling 0.0077）。
- MOSTA 加大内层 LP 预算后（numItermaxEmd=1e7）：单 run 5321 s、26 次外层迭代、π 行最大占比 0.99、nTRE_med 0.0287。

## 未核实

- π 均匀性对其他 10 个 COLLAPSED run 未逐一重算（推理同一，但未验证）。
- seqfish_z2 的 204 个 pred 中部分来自不同 coord-scale（unit / match），溯源问题在阶段 2 处理：以统一 match 重跑 U/T/O。

## 结论与下一步

- MOSTA 的 PASTE 输出全部判为无效，不进入统计；MOSTA 仅用于阶段 4 的质量代理预测能力（不依赖 PASTE）与阶段 5 的前向模型检验。
- seqFISH 全部通过塌缩检查，可进入阶段 2。
