#!/usr/bin/env python
"""Stage E: unified scoring table + reproducible report for the 8 baselines.

Reads ONLY:
  * outputs/baselines/per_pair/<method>/<pair_id>/result.json (machine written)
  * outputs/manifests_shift_v0/shift_val.jsonl (12 dev pairs)
  * supervision.npz via common.load_truth (identity baseline ONLY)
  * the FROZEN existing A0+P3+B2 result table (no new model selection)

Writes: baseline_status.csv, per_pair.csv, summary.csv,
        README_REPRODUCE.txt, REPORT_BASELINES.md
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import platform
import sys
from collections import Counter

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import common as C

OUT = os.path.join(C.ROOT, "outputs/baselines")
PERPAIR = os.path.join(OUT, "per_pair")
B2_CSV = os.path.join(C.ROOT, "outputs/p5_cost/pilot/seed0/b2/eval_best/per_pair.csv")

EIGHT = ["3d-OT", "SLAT", "Spateo", "STalign",
         "STAIR", "GPSA", "STAligner", "SPIRAL"]
CONTROLS = ["PASTE"]
OURS = "ours_A0_P3_B2_frozen"

SCORE_FIELDS = ["warp_ntre", "warp_median", "warp_p90", "pck_0.01",
                "correspondence_acc", "plan_acc", "plan_row_err",
                "plan_eff_cols"]

AUTHOR_FULL_WORKFLOW = {
    "3d-OT": False, "SLAT": False, "Spateo": False, "STalign": False,
    "STAIR": False, "GPSA": False, "STAligner": False, "SPIRAL": False,
    "PASTE": False,  # control: pairwise_align only, no stack/GPA pipeline
}
DEVIATION = {
    "3d-OT": "最小运行：extractor 30 epochs（作者 1150）、otk 按 M 截断（作者 200）、A→B 正向 UnifiedModel、剥离未用 rpy2 导入、obs['truth'] 常量占位",
    "SLAT": "DPCA 维度/k_cutoff 按 M 截断；spot 质心坐标由适配器导出；作者完整 run_SLAT 默认 epochs",
    "Spateo": "选定 commit 的 paste_align 内部 API 不一致而失败，改用同一 commit 的官方 morpho_align（SN-S）；max_iter=200；其对齐矩阵不满足 Pi 行和 1/N 契约，plan_* 记 NA（硬对应保留）",
    "STalign": "LDDMM niter=200（作者默认 5000）；省略未用 atlas 可视化导入",
    "STAIR": "只跑官方 init_align（MNN+刚体），未跑 fine_align；MNN 嵌入为可观测 joint PCA，不是作者 HGAT/STAIR 嵌入",
    "GPSA": "30 epochs（作者 5000）、inducing=20；沿用 v26::fit_gpsa 的 view 顺序与基因筛选；作者模块硬编码 cuda 全局设备",
    "STAligner": "520 epochs（作者 1000）、max_neigh 按 M 截断；单一共享 landmark domain；空间图为各切片作者 Cal_Spatial_Net 的块对角组装",
    "SPIRAL": "仅作者第二阶段 CoordAlignment；阶段一 SPIRAL_integration GNN 未训练，嵌入为可观测 PCA，单一共享 cluster；跳过需 R/vegan 的 AlignCoordSpecific；POT>=0.9 的 cg 兼容重导出",
    "PASTE": "既有对照；沿用 aggsweep/paste_adapter.py 的 pi 加权质心坐标与 paste_compat.py（POT>=0.9）",
}

STATUS_MEANING = {
    "not_installed": "依赖/仓库未安装",
    "install_failed": "安装失败",
    "input_incompatible": "作者方法的前置条件无法由可观测输入满足",
    "run_failed": "运行失败/超时",
    "ok_poor": "运行成功但效果差（warp 均值不优于恒等基线）",
    "ok": "运行成功",
}


def read_results():
    """Read every machine-written result; explicitly fill missing pairs.

    A missing per-pair result.json must NOT silently disappear from the main
    table: it is recorded as run_failed / not_installed with a reason.
    """
    rows = []
    pair_ids = [e["pair_id"] for e in C.read_manifest()]
    for method in EIGHT + CONTROLS:
        d = os.path.join(PERPAIR, method)
        if not os.path.isdir(d):
            for pid in pair_ids:
                rows.append({"method": method, "pair_id": pid,
                             "status": "not_installed",
                             "reason": "no output directory"})
            continue
        seen = set()
        for pid_dir in sorted(os.listdir(d)):
            p = os.path.join(d, pid_dir, "result.json")
            if os.path.isfile(p):
                r = json.load(open(p))
                rows.append(r)
                seen.add(r.get("pair_id"))
        for pid in pair_ids:
            if pid not in seen:
                rows.append({"method": method, "pair_id": pid,
                             "status": "run_failed",
                             "reason": "no result.json produced (run not completed)"})
    return rows


def classify(cnt, n_ok, poor, n_total):
    """Overall method status. ok_poor is reachable only when all n_total
    pairs succeeded AND the mean warp is no better than identity."""
    for s in ("run_failed", "input_incompatible", "install_failed",
              "not_installed"):
        if cnt.get(s):
            return s
    if n_ok == n_total:
        return "ok_poor" if poor else "ok"
    return "run_failed"  # partial coverage without an explicit failure row


def identity_baseline():
    out = []
    for e in C.read_manifest():
        p = C.load_pair(e)
        t = C.load_truth(p)
        s = C.score_coords(p.A_xy, t, p.diag)
        out.append({"pair_id": e["pair_id"], **s})
    return out


def read_b2():
    with open(B2_CSV, newline="") as f:
        return list(csv.DictReader(f))


def fnum(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def mean(vals):
    v = [x for x in vals if x is not None and np.isfinite(x)]
    return float(np.mean(v)) if v else None


def fmt(v, nd=5):
    return "NA" if v is None else f"{v:.{nd}f}"


def main():
    global OUT
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=None,
                    help="scratch output dir for validation; default writes the "
                         "5 final deliverables into outputs/baselines")
    a = ap.parse_args()
    if a.out:
        OUT = os.path.abspath(a.out)
    os.makedirs(OUT, exist_ok=True)
    manifest = C.read_manifest()
    pair_ids = [e["pair_id"] for e in manifest]
    meta = {e["pair_id"]: e for e in manifest}
    rows = read_results()
    ident = identity_baseline()
    ident_mean = mean([r["ntre_mean"] for r in ident])
    b2 = read_b2()

    # ---- per_pair.csv -----------------------------------------------------
    pp_cols = ["method", "overall_status", "pair_id", "status", "reason",
               "output_type",
               "registration_completed", "adapter_derived", "N", "M", "G",
               "f_fine", "diag", "coord_unit", "env_name", "python", "seed",
               "niter_budget", "epochs_budget",
               *SCORE_FIELDS,
               "train_or_fit_s", "inference_s", "end_to_end_s",
               "end_to_end_wall_s", "peak_cpu_mb", "peak_gpu_mb",
               "native_output", "init_json", "commands"]
    by_method = {}
    for r in rows:
        by_method.setdefault(r["method"], []).append(r)
    ident_mean_for_classify = mean([r["ntre_mean"] for r in ident])
    overall_by_method = {}
    for method in EIGHT + CONTROLS:
        rs = by_method.get(method, [])
        cnt = Counter(r.get("status", "not_installed") for r in rs)
        oks = [r for r in rs if r.get("status") == "ok"]
        wm = mean([fnum(r.get("warp_ntre")) for r in oks])
        poor = (wm is not None and wm >= ident_mean_for_classify)
        overall_by_method[method] = classify(cnt, len(oks), poor,
                                             len(pair_ids))
    with open(os.path.join(OUT, "per_pair.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=pp_cols, extrasaction="ignore")
        w.writeheader()
        for method in EIGHT + CONTROLS:
            for r in sorted(by_method.get(method, []), key=lambda x: x["pair_id"]):
                d = {k: r.get(k) for k in pp_cols}
                d["overall_status"] = overall_by_method[method]
                d["init_json"] = json.dumps(r.get("init"), ensure_ascii=False,
                                            sort_keys=True)
                d["commands"] = " | ".join(r.get("commands") or [])
                w.writerow(d)
        # identity control rows (warp only)
        for r in ident:
            d = {k: None for k in pp_cols}
            d.update({"method": "identity_no_registration",
                      "pair_id": r["pair_id"], "status": "ok",
                      "reason": "", "output_type": "identity_coords",
                      "registration_completed": False, "adapter_derived": False,
                      "warp_ntre": r["ntre_mean"], "warp_median": r["ntre_med"],
                      "warp_p90": r["p90"], "pck_0.01": r["pck_0.01"]})
            w.writerow(d)
        # frozen existing our-method rows
        for b in b2:
            d = {k: None for k in pp_cols}
            d.update({
                "method": OURS, "pair_id": b["pair_id"], "status": "ok",
                "reason": "", "output_type": "soft_plan",
                "registration_completed": True, "adapter_derived": False,
                "N": b.get("N"), "M": b.get("M"), "G": b.get("G"),
                "f_fine": b.get("f_fine"),
                "warp_ntre": fnum(b.get("warp_ntre")),
                "correspondence_acc": fnum(b.get("correspondence_acc")),
                "plan_row_err": fnum(b.get("plan_row_err")),
                "plan_eff_cols": fnum(b.get("plan_eff_cols")),
                "train_or_fit_s": None, "end_to_end_s": fnum(b.get("walltime_s")),
                "native_output": "outputs/p5_cost/pilot/seed0/b2/eval_best/per_pair.csv",
                "init_json": json.dumps({"frozen": True, "seed": 0,
                                         "source": "existing B2 seed0 best checkpoint",
                                         "median_p90_pck": "NA (not stored in frozen table)"},
                                        ensure_ascii=False),
            })
            w.writerow(d)

    # ---- summary.csv ------------------------------------------------------
    sm_cols = ["method", "role", "status", "status_counts", "output_type",
               "n_pairs", "n_ok", "author_full_workflow", *SCORE_FIELDS,
               "train_or_fit_s", "inference_s", "end_to_end_s",
               "end_to_end_wall_s", "peak_cpu_mb", "peak_gpu_mb",
               "identity_warp_ntre", "delta_warp_vs_identity",
               "warp_better_than_ours", "note"]
    summaries = []
    with open(os.path.join(OUT, "summary.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=sm_cols, extrasaction="ignore")
        w.writeheader()

        def emit(rec):
            summaries.append(rec)
            w.writerow(rec)

        base = {k: None for k in sm_cols}
        base.update({"method": "identity_no_registration", "role": "control",
                     "status": "ok", "status_counts": "ok:12",
                     "output_type": "identity_coords", "n_pairs": 12, "n_ok": 12,
                     "author_full_workflow": "NA", "identity_warp_ntre": ident_mean,
                     "note": "no registration; source coords used as prediction"})
        for k in SCORE_FIELDS:
            key = {"warp_ntre": "ntre_mean", "warp_median": "ntre_med",
                   "warp_p90": "p90", "pck_0.01": "pck_0.01"}.get(k)
            if key:
                base[k] = mean([r[key] for r in ident])
        emit(base)

        ours_warp = mean([fnum(x.get("warp_ntre")) for x in b2])
        base = {k: None for k in sm_cols}
        base.update({"method": OURS, "role": "ours_frozen", "status": "ok",
                     "status_counts": "ok:12", "output_type": "soft_plan",
                     "n_pairs": len(b2), "n_ok": len(b2),
                     "author_full_workflow": "NA",
                     "warp_ntre": ours_warp,
                     "correspondence_acc": mean([fnum(x.get("correspondence_acc")) for x in b2]),
                     "plan_row_err": mean([fnum(x.get("plan_row_err")) for x in b2]),
                     "plan_eff_cols": mean([fnum(x.get("plan_eff_cols")) for x in b2]),
                     "end_to_end_s": mean([fnum(x.get("walltime_s")) for x in b2]),
                     "identity_warp_ntre": ident_mean,
                     "delta_warp_vs_identity": (ours_warp - ident_mean)
                     if ours_warp is not None else None,
                     "note": "FROZEN existing A0+P3+B2 seed0 best; warp_median/p90/pck/plan_acc are NA (not stored)"})
        emit(base)

        for method in EIGHT + CONTROLS:
            rs = by_method.get(method, [])
            cnt = Counter(r.get("status", "not_installed") for r in rs)
            oks = [r for r in rs if r.get("status") == "ok"]
            warp = mean([fnum(r.get("warp_ntre")) for r in oks])
            poor = (warp is not None and warp >= ident_mean)
            overall = classify(cnt, len(oks), poor, len(pair_ids))
            rec = {k: None for k in sm_cols}
            rec.update({
                "method": method,
                "role": "baseline" if method in EIGHT else "control",
                "status": overall,
                "status_counts": ";".join(f"{k}:{v}" for k, v in sorted(cnt.items())),
                "output_type": (oks[0].get("output_type") if oks else None),
                "n_pairs": len(pair_ids), "n_ok": len(oks),
                "author_full_workflow": AUTHOR_FULL_WORKFLOW.get(method, "NA"),
                "identity_warp_ntre": ident_mean,
                "delta_warp_vs_identity": (warp - ident_mean)
                if warp is not None else None,
                "warp_better_than_ours": (warp < ours_warp)
                if (warp is not None and ours_warp is not None) else None,
                "note": DEVIATION.get(method, ""),
            })
            for k in SCORE_FIELDS:
                rec[k] = mean([fnum(r.get(k)) for r in oks])
            for k in ("train_or_fit_s", "inference_s", "end_to_end_s",
                      "end_to_end_wall_s", "peak_cpu_mb", "peak_gpu_mb"):
                rec[k] = mean([fnum(r.get(k)) for r in oks])
            emit(rec)

    # ---- baseline_status.csv ---------------------------------------------
    st_cols = ["method", "role", "env_name", "python", "overall_status",
               "status_meaning", "status_counts", "output_type",
               "registration_completed", "adapter_derived",
               "author_full_workflow", "n_ok", "n_total",
               "main_failure_reason", "deviation_or_patch",
               "mean_warp_ntre", "identity_warp_ntre",
               "mean_end_to_end_wall_s", "mean_peak_gpu_mb", "mean_peak_cpu_mb"]
    with open(os.path.join(OUT, "baseline_status.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=st_cols, extrasaction="ignore")
        w.writeheader()
        for s in summaries:
            m = s["method"]
            if m in ("identity_no_registration", OURS):
                continue
            rs = by_method.get(m, [])
            oks = [r for r in rs if r.get("status") == "ok"]
            fails = [r.get("reason", "") for r in rs
                     if r.get("status") != "ok" and r.get("reason")]
            rec = {k: None for k in st_cols}
            rec.update({
                "method": m,
                "role": s["role"],
                "env_name": (oks[0].get("env_name") if oks else None),
                "python": (oks[0].get("python") if oks else None),
                "overall_status": s["status"],
                "status_meaning": STATUS_MEANING.get(s["status"], ""),
                "status_counts": s["status_counts"],
                "output_type": s["output_type"],
                "registration_completed": (all(r.get("registration_completed")
                                               for r in oks) if oks else False),
                "adapter_derived": (oks[0].get("adapter_derived") if oks else None),
                "author_full_workflow": AUTHOR_FULL_WORKFLOW.get(m, "NA"),
                "n_ok": len(oks), "n_total": len(pair_ids),
                "main_failure_reason": (fails[0][:300] if fails else ""),
                "deviation_or_patch": DEVIATION.get(m, ""),
                "mean_warp_ntre": s["warp_ntre"],
                "identity_warp_ntre": ident_mean,
                "mean_end_to_end_wall_s": s["end_to_end_wall_s"],
                "mean_peak_gpu_mb": s["peak_gpu_mb"],
                "mean_peak_cpu_mb": s["peak_cpu_mb"],
            })
            w.writerow(rec)

    # ---- README_REPRODUCE.txt --------------------------------------------
    lines = [
        "8-baseline comparison - reproduction notes (AggReg / shift_val dev set)",
        "=" * 78,
        "",
        "DATA CONTRACT",
        "  manifest : outputs/manifests_shift_v0/shift_val.jsonl (12 dev pairs)",
        "  A = source cells: source_xy [N,2] + source_counts [N,351] raw integer counts",
        "  B = count-summed fine spots: fine_xy [M,2] + fine_counts [M,351]",
        "  N != M, M << N; the 'f_fine' label is NOT cells-per-spot.",
        "  observation_relation = shared_cells_sum; coord_unit = pixel;",
        "  normalization = none; diag = meta['diag'] (per pair).",
        "  supervision.npz is opened ONLY in run_method.py's final scoring block;",
        "  no truth position / true correspondence / spot_of_cell / oracle cell",
        "  count is ever passed to a method, its init, or its acceptance rule.",
        "",
        "UNIFIED SCORING (identical to eval_p3.py::ntre)",
        "  err = ||pred_xy - gt|| / diag ; warp_ntre=mean, warp_median, p90,",
        "  pck_0.01 = fraction(err < 0.01).",
        "  correspondence_acc only for methods with a legal hard correspondence;",
        "  plan_* only for methods natively emitting a soft plan; missing -> NA.",
        "  plan_eff_cols = mean exp(-sum cond*log cond) with cond = N*Pi,",
        "  EXACTLY eval_p3.py::metrics / eval_p5.py (the frozen B2 table's",
        "  definition). A scoring-only rescore from the saved plan .npy files",
        "  is logged in outputs/baselines/plan_rescore_audit.json; no method",
        "  was re-run and no coordinate/status/timing field was changed.",
        "  embedding_only is NOT a completed coordinate registration.",
        "  Plan validity: PASTE (soft_plan) and SPIRAL (GWD matrix) have Pi",
        "  row sums exactly 1/N -> plan_* evaluated. Spateo's morpho_align",
        "  matrix does NOT (measured row sums ~1e-11..1.0, mean ~0.14), so its",
        "  plan_* cells are NA; the adapter-derived argmax hard correspondence",
        "  is still legal and correspondence_acc is kept. See",
        "  outputs/baselines/spateo_plan_scope_audit.json.",
        "",
        "FIXED RUN CONFIGURATION (no per-method tuning)",
        "  seed = 0 ; device = cpu (GPSA follows its author-hardcoded cuda global)",
        "  --niter 200 ; --epochs 30 ; --stalign-niter 200 ; --timeout 3600",
        "  All per-method budgets were fixed BEFORE the full run and recorded in",
        "  each per_pair result.json (niter_budget / epochs_budget).",
        "  --epochs only reaches adapters whose signature accepts it: 3d-OT",
        "  (extractor_epochs=30), GPSA (epochs=30), STAligner (clamped to",
        "  max(520, epochs) => 520). PASTE/SLAT/STAIR/STalign/Spateo/SPIRAL",
        "  use niter or author-internal budgets; actual values are in init.",
        "  Stage-C smoke results for pair shift_n256_f8-16_k1_p0012 were",
        "  written with epochs_budget=100. They were archived under",
        "  outputs/baselines/smoke_archive/ and RE-RUN with the locked config",
        "  before Stage E; every row of the final table therefore has",
        "  epochs_budget=30 and niter_budget=200.",
        "",
        "TRAINING SCOPE / SEEDS",
        "  Every baseline here is PER-PAIR UNSUPERVISED FITTING; there is NO",
        "  cross-task supervised training. seed=0 is fixed for the random methods",
        "  (see result.json::init.seed_scope for exactly what the seed controls).",
        "  No multi-seed repetition was run in this round (open item).",
        "  The frozen seed0 weights of our own method are used ONCE and are NOT",
        "  disguised as 3 independent training seeds by repeated inference.",
        "  z2/z5 are two optical z-planes of the SAME seqFISH slice: these 12",
        "  shift_val results are NOT an independent-tissue test.",
        "",
        "COMMANDS (server, from ~/xjj/agg_consistent_reg)",
        "  <venv>/bin/python -u baselines/stage_a_contract.py",
        "  <venv>/bin/python -u baselines/stage_a_methods.py",
        "  <venv>/bin/python -u baselines/stage_b_probe.py",
        "  <venv>/bin/python -u baselines/stage_c_smoke.py",
        "  <venv>/bin/python -u baselines/stage_c_imports.py",
        "  <venv>/bin/python -u baselines/stage_c_install_spateo.py",
        "  <venv>/bin/python -u baselines/run_all.py --smoke --methods <all> \\",
        "      --tag smoke_* --niter 200 --epochs 30",
        "  <venv>/bin/python -u baselines/run_all.py \\",
        "      --methods PASTE SLAT STalign Spateo STAIR GPSA STAligner SPIRAL \\",
        "      --tag full_v1_main --niter 200 --epochs 30 --stalign-niter 200 \\",
        "      --timeout 3600 --resume",
        "  <venv>/bin/python -u baselines/run_all.py --methods 3d-OT \\",
        "      --tag full_v1_3dot --niter 200 --epochs 30 --timeout 3600 --resume",
        "  # Stage-D/E finalization (baselines/finalize_after_full.py):",
        "  <venv>/bin/python -u baselines/run_all.py --methods PASTE SLAT STalign STAIR \\",
        "      --pair-ids shift_n256_f8-16_k1_p0012 --tag full_v1_p0012_locked \\",
        "      --seed 0 --device cpu --niter 200 --epochs 30 --stalign-niter 200 \\",
        "      --timeout 3600      # locked-config re-run of archived smoke rows",
        "  <venv>/bin/python -u baselines/rescore_plans.py",
        "  <venv>/bin/python -u baselines/fix_spateo_plan_scope.py",
        "  <venv>/bin/python -u baselines/summarize_baselines.py",
        "  (driver python = ~/xjj/aggsweep_work/venv/bin/python, py3.12.9)",
        "",
        "ISOLATED ENVIRONMENTS (AggReg main env ~/xjj/aggsweep_work/venv UNTOUCHED)",
        "  aggreg_venv  ~/xjj/aggsweep_work/venv                py3.12.9 POT0.9.7 (STalign, PASTE)",
        "  env_slat     ~/xjj/aggsweep_work/env_slat            py3.11.18 (SLAT, 3d-OT, STAIR, GPSA)",
        "  env_staligner baselines/env_staligner                 py3.10.21 (STAligner: annoy1.17.3, hnswlib0.8.0, torch_sparse wheel)",
        "  spapath      ~/miniconda3/envs/spapath                py3.10.21 POT0.9.5 (SPIRAL)",
        "  env_spateo   baselines/env_spateo                     py3.10.21 (pyvista, shapely, opencv-python-headless==4.10.0.84, colorcet; numpy PINNED 1.26.4)",
        "  pytorch-revgrad 0.2.0 additionally installed into spapath only",
        "",
        "SOURCE PROVENANCE (pinned commits)",
        "  3d-OT  : ~/xjj/Xing-v26/3d-OT-main (existing v26 asset)",
        "  SLAT   : dfb2b01d6fd52d5eeb88b8f17a69be6daaacdad4 (v26 sources.json)",
        "  GPSA   : 003feddfaaacf836bed1a597444878dbd47cbef0 (v26 sources.json)",
        "  STalign: b2068edc98974efa54537eca194736e177bbe11d (v26 SOURCE.json)",
        "  PASTE  : ~/xjj/Xing-v26/3d-OT-main/Benchmarking/paste",
        "  Spateo : 1bd8a35e6e7b0dfc712d76b1c32987dc06652774 (baselines/vendor_clone.json)",
        "  STAIR  : ea8e4750de4838c2a85f84a6627c3fb4e08ab9c8",
        "  STAligner: 85ca4ce34072a37b949733aa55a3d3854ed89038",
        "  SPIRAL : 5e043a9e583d6d8507866a194325821383d86f5e",
        "  all 4 downloaded repos: local clone/ZIP -> commit + sha256 recorded in",
        "  baselines/vendor_clone.json / vendor_manifest.json -> uploaded as",
        "  baselines/vendor_upload.tar.gz (318 entries, 6.78 MB).",
        "",
        "COMPATIBILITY PATCHES (no numerical method reimplementation)",
        "  PASTE      : aggsweep/paste_compat.py (POT>=0.9.3 line-search callback arity)",
        "  STalign    : AST drops unused nrrd/tornado/plotly atlas imports",
        "  3d-OT      : utils.py module-scope rpy2/mclust import removed (no R on server);",
        "               all numerical code unchanged; obs['truth'] = constant zeros",
        "  Spateo     : paste_align of this commit is broken (see report); used morpho_align",
        "  GPSA       : follows author module-level device global",
        "  STAligner  : max_neigh clamped to min(k, M-1)",
        "  SPIRAL     : non-numeric batch labels; AlignCoordSpecific no-op;",
        "               ot.gromov.cg <- ot.optim.cg re-export for POT>=0.9",
        "  3d-OT otk  : clamped author otk=200 to M (sinkhorn topk needs k<=M)",
        "",
        "OUR FROZEN BASELINE",
        "  outputs/p5_cost/pilot/seed0/b2/eval_best/per_pair.csv (seed0 best.pt kept;",
        "  NO model re-selection). Its frozen table does not store warp_median/p90/",
        "  pck/plan_acc -> those cells are NA, not re-evaluated.",
        "  Note: 'B2' here is the P5 pilot arm b2 (head_mode=edge_zerores): the full",
        "  edge head with the aggregation-residual input zeroed, trained on the same",
        "  P3 solver. It is NOT the pure P3 baseline; do not relabel it as such.",
        "",
        "same-information UOT+TPS",
        "  Located at Xing-v26/experiments/benchmark_expansion_v26/fit.py::",
        "  same_info_uot_tps (a named CONTROL inside that project's framework,",
        "  not a standalone package). Its published v26 results use Broad36/",
        "  Stress117/DLPFC6 data with a different truth/normalisation scale;",
        "  those numbers are NOT mixed into this 12-pair main table.",
        "  Retained as a named existing control; see REPORT_BASELINES.md.",
        "",
        "STATUS VOCABULARY",
    ]
    for k, v in STATUS_MEANING.items():
        lines.append(f"  {k:22s} {v}")
    lines += ["", f"generated on {platform.platform()} / python {platform.python_version()}",
              "generator: baselines/summarize_baselines.py", ""]
    open(os.path.join(OUT, "README_REPRODUCE.txt"), "w",
         encoding="utf-8").write("\n".join(lines))

    # ---- REPORT_BASELINES.md ---------------------------------------------
    by_m = {s["method"]: s for s in summaries}
    rk = sorted([s for s in summaries if s["method"] in EIGHT + CONTROLS
                 and s["warp_ntre"] is not None], key=lambda x: x["warp_ntre"])
    rep = [
        "# 8 篇空间组学配准/对应推断基线对比报告",
        "",
        "## 0. 结论摘要",
        "",
        f"- 12 个 `shift_val` 开发任务、8 篇基线 + 既有 PASTE 对照，全部实际尝试，**没有按成绩丢弃任何方法**。",
        f"- 恒等（不做配准）warp nTRE = {fmt(ident_mean)}；冻结的 `A0+P3+B2`（P5 pilot b2 臂）warp nTRE = {fmt(ours_warp)}。",
        f"- 主表按 warp nTRE 升序：见下表。**warp 与 correspondence acc 是不同口径**，不可互相替代。",
        "",
        "| 方法 | 状态 | 输出类型 | warp nTRE | median | p90 | PCK@1% | corr acc | 端到端(s) | 作者完整流程 |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    for s in rk:
        rep.append(
            f"| {s['method']} | {s['status']} | {s['output_type']} | "
            f"{fmt(s['warp_ntre'])} | {fmt(s['warp_median'])} | "
            f"{fmt(s['warp_p90'])} | {fmt(s['pck_0.01'], 4)} | "
            f"{fmt(s['correspondence_acc'], 4)} | "
            f"{fmt(s['end_to_end_wall_s'], 1)} | "
            f"{AUTHOR_FULL_WORKFLOW.get(s['method'], 'NA')} |")
    rep += [
        "",
        f"- `identity_no_registration` warp={fmt(ident_mean)}；"
        f"`{OURS}` warp={fmt(ours_warp)}（median/p90/PCK/plan_acc 在冻结表中未存储，记 NA）。",
        "- 标注 `warp_better_than_ours` 只表示 warp 数值更低，**不等于方法更优**："
        "多数基线输出的是刚体/连续形变坐标，而我们的方法是软对应计划，二者目标不同。",
        "",
        "## 1. 实际执行与状态分类",
        "",
        "| 方法 | 环境 | overall status | 各状态计数 | 主要失败原因 |",
        "| --- | --- | --- | --- | --- |",
    ]
    for s in summaries:
        if s["method"] in ("identity_no_registration", OURS):
            continue
        rs = by_method.get(s["method"], [])
        fails = [r.get("reason", "") for r in rs
                 if r.get("status") != "ok" and r.get("reason")]
        rep.append(f"| {s['method']} | "
                   f"{(rs[0].get('env_name') if rs else 'NA')} | "
                   f"{s['status']} | {s['status_counts']} | "
                   f"{(fails[0][:90] if fails else '—')} |")
    rep += [
        "",
        "### 1.1 运行成功但效果差（明确区分，不写成失败）",
        "",
    ]
    poor = [s for s in summaries if s["status"] == "ok_poor"]
    if poor:
        for s in poor:
            rep.append(f"- **{s['method']}**：12/12 运行成功，输出坐标合法，"
                       f"但 warp 均值 {fmt(s['warp_ntre'])} ≥ 恒等基线 {fmt(ident_mean)}，"
                       "即配准没有带来收益。记为 `ok_poor`。")
    else:
        rep.append("- 本轮无 `ok_poor`（所有成功方法的 warp 均值均优于恒等基线）。")
    rep += [
        "",
        "### 1.2 真实失败与未闭合项（不写成已完成）",
        "",
        "- **Spateo / paste_align**：选定 commit (`1bd8a35…`) 内部 API 不一致——"
        "`alignment/methods/paste.py` 用旧关键字 `layer=` 调用新版的 "
        "`deprecated_utils.align_preprocess(rep_layer=…)`，且解包 7 个返回值而实际返回 8 个。"
        "首次最小运行报 `TypeError: align_preprocess() got an unexpected keyword argument 'layer'`。"
        "本轮未修改作者源码，改用**同一 commit 的另一个官方入口** `morpho_align`（SN-S 刚体+非刚体）。"
        "因此 Spateo 结果是 `morpho_align` 的，不是 `paste_align` 的。",
        "- **SPIRAL 不是作者完整流程**：服务器无 R / rpy2 / vegan，"
        "作者的 `mclust_R` 聚类与 `CoordAlignment.AlignCoordSpecific` 无法运行；"
        "阶段一 `SPIRAL_integration` GNN 也未训练（其模型硬编码 `.cuda()`）。"
        "本轮只跑作者第二阶段 `CoordAlignment`（AlignClust/AlignPairs/AlignCoordShared），"
        "输入嵌入为可观测 joint PCA、所有点声明为单一共享 cluster，"
        "并用 no-op 跳过在单一共享 cluster 下本就为空操作的 R 步骤。"
        "**该行是最小适配运行，不能作为 SPIRAL 原生性能结论**。",
        "- **3d-OT**：作者 `pairwise_align_reverse` 训练方向为 B→A；"
        "为获得 A→B 输出，用同一个未修改的 `UnifiedModel`/`train` 在 `[graphA, graphB]` 上训练 1 轮，"
        "再把作者逐点云 min-max 归一化反变换回物理单位。该反变换与方向适配均为 adapter 步骤，已标注。",
        "- **STAIR**：只跑官方 `init_align`（MNN + `best_fit_transform`），"
        "`fine_align` 需要作者的空间域标签与 alpha-shape 边界，本轮不从可观测数据构造，故未运行；"
        "MNN 嵌入是可观测 joint PCA，不是作者 HGAT/STAIR 嵌入。",
        "- **GPSA / STAligner / 3d-OT / STalign** 均为**最小运行**（epochs / inducing / niter 低于作者默认），"
        "在 `README_REPRODUCE.txt` 与每行 `init` 中逐项记录。",
        "- **阶段 C smoke 结果的配置不一致（已修复）**：smoke 只覆盖最小任务 "
        "`shift_n256_f8-16_k1_p0012`，当时写入 `epochs_budget=100`，而阶段 D 锁定为 30。"
        "其中 PASTE/SLAT/STAIR/STalign/SPIRAL 的适配器不消费 `epochs`，STAligner 用 "
        "`max(520, epochs)`，因此数值不受影响，但元数据不一致。阶段 D 结束后已把 6 个方法的 "
        "p0012 结果归档到 `outputs/baselines/smoke_archive/`，并用锁定配置重跑，"
        "主表所有行统一为 `epochs_budget=30`。这是工程一致性修复，不是按成绩重选结果。",
        "- **plan_eff_cols 口径统一（已修复）**：`common.score_plan` 初版直接用 `Pi`（行和 1/N）"
        "算有效列数，而 `eval_p3.py::metrics` / `eval_p5.py` 用的是 `cond = N*Pi`（行和 1），"
        "二者相差 `N^(-1/N)`。已把评分函数对齐到官方定义，并从保存的 `paste_plan.npy` / "
        "`spateo_morpho_plan.npy` 重算已有结果行的 `plan_*` 三个派生字段，"
        "审计见 `outputs/baselines/plan_rescore_audit.json`。**没有重跑任何方法**，"
        "坐标、状态、耗时、输出类型均未改动。",
        "- **Spateo 的 plan 指标记 NA（契约有效性修正）**：实测 `morpho_align` 返回的对齐矩阵"
        "行和约 `1e-11 ~ 1.0`（均值约 0.14），而统一口径要求 `Pi` 行和 `1/N`；"
        "继续算会得到 `plan_row_err≈1.0`、`plan_eff_cols<1` 这类不可能值。"
        "因此 12 行 `plan_*` 全部记 NA，审计见 `outputs/baselines/spateo_plan_scope_audit.json`。"
        "该矩阵 `argmax` 得到的 A→B 硬对应仍是合法输出，`correspondence_acc` 保留并标注为 "
        "adapter-derived；warp、状态、耗时、输出类型未改动。PASTE 与 SPIRAL 的计划行和严格为 "
        "`1/N`，计划指标保留。**这是有效性判定，不是按成绩丢弃方法或指标**。",
        "- **same-information UOT+TPS**：定位到 "
        "`Xing-v26/experiments/benchmark_expansion_v26/fit.py::same_info_uot_tps`，"
        "它是既有 v26 框架内的**命名控制方法**，不是独立外部包。"
        "其既有结果基于 Broad36 / Stress117 / DLPFC6 与不同真值/归一化尺度，"
        "**不可混入本轮 12 对主表**；本轮未对其重跑或重新实现同名替代品，列为未闭合项。",
        "- **PASTE2 / 其他 v26 对照**：本轮按附件只保留 PASTE 与 UOT+TPS 的既有口径，未扩展。",
        "- **多 seed 重复 / 独立组织测试**：本轮所有基线为逐对无监督拟合，统一 `seed=0`，"
        "未做多 seed 重复；`z2/z5` 是同一 seqFISH 切片的两个光学 z 平面，"
        "**不是独立组织测试**，独立 embryo2 未评估。冻结的 seed0 权重只复用一次，"
        "未通过重复推理伪装成 3 个独立训练 seed。",
        "",
        "### 1.3 时间、资源与初始化（12 对均值；逐对明细见 `per_pair.csv`）",
        "",
        "| 方法 | train/fit (s) | inference (s) | end-to-end (s) | wall (s) | peak CPU (MB) | peak GPU (MB) | seed 作用域 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    for s in summaries:
        if s["method"] in ("identity_no_registration", OURS):
            continue
        rs = [r for r in by_method.get(s["method"], []) if r.get("status") == "ok"]
        scope = (rs[0].get("init") or {}).get("seed_scope") if rs else None
        scope = str(scope or "NA").replace("|", "/")[:70]
        rep.append(f"| {s['method']} | {fmt(s['train_or_fit_s'], 1)} | "
                   f"{fmt(s['inference_s'], 1)} | {fmt(s['end_to_end_s'], 1)} | "
                   f"{fmt(s['end_to_end_wall_s'], 1)} | "
                   f"{fmt(s['peak_cpu_mb'], 1)} | {fmt(s['peak_gpu_mb'], 1)} | "
                   f"{scope} |")
    rep += [
        "",
        "- `peak_gpu_mb` 是进程内 `torch.cuda.max_memory_allocated()`；本轮统一 `--device cpu`，"
        "非零值仅来自作者模块内部自行创建的 CUDA 张量（GPSA 等），不代表 GPU 训练。",
        "- `init` 完整字典逐对保存在 `per_pair.csv::init_json`（作者入口、预算、兼容补丁、"
        "是否只跑部分流程、坐标反变换说明等）。",
        "",
        "## 2. 输入契约差异（必须如实说明）",
        "",
        "8 篇方法绝大多数为「两张同类型切片/两个同粒度点集」设计，假设两侧同为细胞或同为 spot；"
        "本轮 **A 是 N 个单细胞，B 是 M 个由同一批细胞计数求和得到的聚合 spot**（M ≪ N）。"
        "对本轮基线而言这是**降分辨率对应推断**，不是标准切片配准。",
        "由此产生三处必须显式处理的适配：`N ≠ M`（OT 计划为 [N,M]）、"
        "`f_fine` 标签不等于每 spot 细胞数、空 spot 只能由可观测计数行和判定。",
        "所有方法使用同一份可观测表达与坐标；`supervision.npz` 只在最终评分块打开。",
        "",
        "## 3. 输出类型登记",
        "",
        "| 方法 | output_type | adapter_derived | 是否完成坐标配准 |",
        "| --- | --- | --- | --- |",
    ]
    for s in summaries:
        if s["method"] in ("identity_no_registration", OURS):
            continue
        rs = [r for r in by_method.get(s["method"], []) if r.get("status") == "ok"]
        ad = rs[0].get("adapter_derived") if rs else None
        done = all(r.get("registration_completed") for r in rs) if rs else False
        rep.append(f"| {s['method']} | {s['output_type']} | {ad} | {done} |")
    rep += [
        "",
        "- 仅嵌入输出（`embedding_only`）不算完成配准；本轮无方法落入该类型。",
        "- `adapter_derived=True` 表示坐标/对应由适配器步骤导出，不冒称作者原生结果。",
        "- 表中 `output_type` 是主输出；部分方法同时给出合法附加输出，"
        "按「只有合法对应/计划输出才评估相应指标」登记："
        "`PASTE`（主 `soft_plan`）另给 adapter-derived 坐标与硬对应，计划行和严格 `1/N`；"
        "`SPIRAL`（主 `continuous_transform`）另给作者 GWD 软计划与硬对应，行和严格 `1/N`；"
        "`SLAT`（主 `hard_correspondence`）另给 spot 质心坐标；"
        "`Spateo`（主 `continuous_transform`）另给 adapter-derived 硬对应，"
        "但其对齐矩阵不满足 `Pi` 契约，故 `plan_*` 为 NA。",
        "",
        "## 4. 与 `A0+P3+B2` 的关系",
        "",
        f"- 冻结来源：`outputs/p5_cost/pilot/seed0/b2/eval_best/per_pair.csv`，"
        f"12 对同一 manifest、同一 seed0 `best.pt`，**未重选模型**。",
        f"- 其 warp nTRE = {fmt(ours_warp)}；本表中低于该值的方法只说明在该指标上数值更小，"
        "不构成「基线优于我们方法」的方法学结论（目标函数、输出类型、监督信号均不同）。",
        "- 该冻结臂 `b2` 是 P5 pilot 的「完整边网络 + 聚合残差输入置零」对照，"
        "并非纯 P3；不要把它改写成 P3。P5 的完整判定为负结果（B3 未超过 B2），"
        "生产基线保持 P3，详见 `REPORT_P5_COST.md`。",
        "",
        "## 5. 交付文件",
        "",
        "- `baseline_status.csv`：方法级状态/环境/偏差/失败原因。",
        "- `per_pair.csv`：逐任务逐方法明细（含恒等与冻结 B2 行）。",
        "- `summary.csv`：方法级统一评分主表。",
        "- `README_REPRODUCE.txt`：commit、环境、版本、补丁、运行命令、配置。",
        "- `REPORT_BASELINES.md`：本报告。",
        "",
        "所有数值来自 `outputs/baselines/per_pair/*/*/result.json` 的实际运行，"
        "未运行的内容一律记为 NA 或明确列为未闭合项。",
        "",
    ]
    open(os.path.join(OUT, "REPORT_BASELINES.md"), "w",
         encoding="utf-8").write("\n".join(rep))

    print("identity_warp_ntre =", fmt(ident_mean))
    print("ours_warp_ntre     =", fmt(ours_warp))
    print("rows:", len(rows), " per_pair methods:", len(by_method))
    for s in summaries:
        print(f"  {s['method']:28s} {s['status']:12s} "
              f"warp={fmt(s['warp_ntre'])} n_ok={s['n_ok']}")
    print("written:", ", ".join(
        ["baseline_status.csv", "per_pair.csv", "summary.csv",
         "README_REPRODUCE.txt", "REPORT_BASELINES.md"]))


if __name__ == "__main__":
    main()
