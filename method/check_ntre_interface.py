#!/usr/bin/env python
"""Stage-C interface audit: plan freeze, transform composition, solver parity.

Run on the 2-task interface-check output. Observation-only except for the
nTRE numbers, which are read from the already-written trajectory.csv.
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np
import torch

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
torch.use_deterministic_algorithms(True)

from aggreg.geometry_refine import prepare_frozen_init, solve_pair_geometry
from aggreg.p5_inference import prepare_frozen, solve_pair_p5
from eval_p5 import load_config as load_p5_config, load_head, load_model
from run_p3 import build_observation
from aggreg.data.feature_pca import load_extractor
import yaml

DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="outputs/ntre_geometry/_interface_check")
    ap.add_argument("--pair", default="shift_n1024_f4-8_k0_p0001")
    args = ap.parse_args()
    gcfg = yaml.safe_load(open("configs/ntre_geometry.yaml", encoding="utf-8"))
    conf5, cfg = load_p5_config(gcfg["p5_config"])
    ent = [json.loads(l) for l in open(gcfg["manifest"]) if l.strip()]
    e = [x for x in ent if x["pair_id"] == args.pair][0]
    ex = load_extractor(gcfg["feature_pca"])
    model, flags = load_model(gcfg["model_ckpt"])
    g_dim = __import__("scipy.sparse", fromlist=["x"]).load_npz(
        os.path.join(e["dir"], "source_counts.npz")).shape[1]
    head, _ = load_head(gcfg["head_ckpt"], gcfg["head_mode"], model.eps,
                        g_dim, DEV)
    o, cv, fc, meta, clat = build_observation(e["dir"], ex)

    # --- (1) generalised solver with ALL hooks off must equal solve_pair_p5 ---
    f0 = prepare_frozen(model, o, fc, clat, cfg)
    a = solve_pair_p5(model, o, fc, head, cfg, coarse_lattice=clat,
                      frozen=f0, diff_last_round=False)
    f1 = prepare_frozen_init(model, o, fc, clat, cfg, theta_init=None)
    b = solve_pair_geometry(model, o, fc, head, cfg, coarse_lattice=clat,
                            frozen=f1, init_transform=None, robust=False,
                            lambda_anchor=0.0, traj=None)
    dtheta = float((a["theta"] - b["theta"]).abs().max())
    dpi = float((a["pi"] - b["pi"]).abs().max())
    dwarp = float((a["pred_xy_warp"] - b["pred_xy_warp"]).abs().max())
    parity = {"theta_max_abs": dtheta, "pi_max_abs": dpi,
              "warp_max_abs": dwarp,
              "ot_calls_equal": a["ot_calls"] == b["ot_calls"],
              "PASS": bool(dtheta < 1e-6 and dpi < 1e-9 and dwarp < 1e-6
                           and a["ot_calls"] == b["ot_calls"])}

    # --- (2) saved outputs: plan freeze + init applied exactly once ---------
    root = os.path.join(args.out, "predictions")
    P = {g: dict(np.load(os.path.join(root, g, args.pair, "predictions.npz"),
                         allow_pickle=False))
         for g in ("I0", "G0", "G1", "G2", "G3", "R1")}
    plan_frozen = {
        "G1_fine_identical": bool(np.array_equal(P["G0"]["pi"], P["G1"]["pi"])),
        "G1_coarse_identical": bool(np.array_equal(P["G0"]["pi_coarse"],
                                                   P["G1"]["pi_coarse"])),
        "G1_transport_identical": bool(np.array_equal(
            P["G0"]["pred_xy_transport"], P["G1"]["pred_xy_transport"])),
        "R1_fine_identical": bool(np.array_equal(P["G0"]["pi"], P["R1"]["pi"])),
    }
    init_json = json.loads(str(np.asarray(P["G3"]["init_json"]).item()))
    ti = np.asarray(init_json["theta_init"], dtype=np.float64)
    loop_start = np.asarray(init_json["loop_start_theta"], dtype=np.float64)
    steps = json.loads(str(np.asarray(P["G3"]["steps_json"]).item()))
    by_kind = {s["kind"]: f"traj_{s['index']:03d}" for s in steps}
    I0_saved = np.asarray(P["I0"]["pred_xy_warp"], dtype=np.float64)
    I0_loop = np.asarray(P["G3"][by_kind["I0"]], dtype=np.float64)
    warm = np.asarray(P["G3"][by_kind["warm_start"]], dtype=np.float64)
    composition = {
        "theta_init_vs_loop_start_max_abs": float(np.abs(ti - loop_start).max()),
        "I0_step_vs_warm_start_max_abs": float(np.abs(I0_loop - warm).max()),
        "I0_saved_vs_loop_I0_max_abs": float(np.abs(I0_saved - I0_loop).max()),
        "init_transform_double_applied": init_json["init_transform_double_applied"],
        "P0_from_own_native_loop": init_json["P0_from_own_native_loop"],
        "PASS": bool(np.abs(ti - loop_start).max() < 1e-5
                     and np.abs(I0_loop - warm).max() < 1e-6
                     and np.abs(I0_saved - I0_loop).max() < 1e-5),
    }

    # --- (3) finite checks + robust-step details --------------------------
    finite = {}
    for g, p in P.items():
        finite[g] = {
            "warp_finite": bool(np.isfinite(p["pred_xy_warp"]).all()),
            "theta_finite": bool(np.isfinite(p["theta"]).all()),
            "plan_rows_sum_relerr": (float(np.abs(
                p["pi"].astype(np.float64).sum(1) - 1.0 / p["pi"].shape[0]).max()
                * p["pi"].shape[0]) if p["pi"].shape[0] > 1 else None),
        }
    robust = {}
    for g in ("G1", "G3", "R1"):
        rec = json.loads(str(np.asarray(P[g]["robust_records_json"]).item()))
        if g == "G3":
            rec = [x for rr in rec for x in rr["steps"]]
        robust[g] = {"n_steps": len(rec),
                     "n_accepted": int(sum(1 for x in rec if x["accepted"])),
                     "sum_backtracks": int(sum(x["backtracks"] for x in rec)),
                     "E_first": rec[0]["E"] if rec else None,
                     "E_last": rec[-1]["E"] if rec else None,
                     "huber_fine_mean_first": rec[0]["huber_fine_mean"] if rec else None,
                     "conf_fine_mean_first": rec[0]["conf_fine_mean"] if rec else None,
                     "theta_change_first_last": float(np.abs(
                         np.asarray(rec[-1]["theta"]) -
                         np.asarray(rec[0]["theta"])).max()) if rec else None}

    report = {"pair": args.pair, "solver_parity": parity,
              "plan_frozen": plan_frozen, "composition": composition,
              "finite": finite, "robust": robust,
              "all_pass": bool(parity["PASS"] and composition["PASS"]
                               and all(plan_frozen.values())
                               and all(v["warp_finite"] and v["theta_finite"]
                                       for v in finite.values()))}
    dest = os.path.join(args.out, "interface_audit.json")
    json.dump(report, open(dest, "w", encoding="utf-8"),
              ensure_ascii=False, indent=1, default=str)
    print(json.dumps(report, ensure_ascii=False, indent=1, default=str))


if __name__ == "__main__":
    main()
