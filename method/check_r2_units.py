#!/usr/bin/env python
"""Coordinate-unit check for the frozen R2 chain.

Purpose: decide whether the geometric cost, B2 geometry input, length
thresholds, regularisation and rigid fit are normalised by OBSERVABLE scale, or
whether the pipeline silently depends on the physical coordinate unit.

Protocol (fixed, no task selection by score):
  * first pair of each manifest, in manifest order;
  * original scale and global rescaling s = 0.1 and s = 10;
  * EVERY spatial coordinate, fine/coarse half-width, geometry length metadata
    and the existing initialisation translation are multiplied by the same s;
    expression, IDs, counts and frozen features are untouched;
  * predicted coordinates are divided by s and compared with s = 1.

The script never opens `supervision.npz`: equivalence is a property of the
observable pipeline, so no truth and no nTRE is used to choose anything.
"""
from __future__ import annotations

import copy
import json
import os

import numpy as np
import torch
import yaml

from aggreg.data.feature_pca import load_extractor
from aggreg.geometry_refine import (pca_mnn_init, prepare_frozen_init,
                                    robust_refit, solve_pair_geometry)
from eval_p5 import load_config as load_p5_config, load_head, load_model
from run_p3 import build_observation
from run_ntre_geometry import load_raw_observables

DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def scaled_obs(o, clat, s):
    q = copy.copy(o)
    q.source_xy = (o.source_xy.double() * s).float()
    q.target_xy = (o.target_xy.double() * s).float()
    q.target_halfwidth = (o.target_halfwidth.double() * s).float()
    cl = [None, None]
    for i in range(2):
        if clat[i] is not None:
            cl[i] = np.asarray(clat[i], dtype=np.float64) * s
    return q, (cl[0], cl[1])


def run_chain(model, head, cfg, gcfg, o, fc, clat, theta_init):
    """Full R2: MNN-driven G3 upstream + final rigid tail."""
    frozen = prepare_frozen_init(model, o, fc, clat, cfg, theta_init=theta_init)
    D_fit = float(frozen["ls"])
    g3 = solve_pair_geometry(
        model, o, fc, head, cfg, coarse_lattice=clat, frozen=frozen,
        init_transform=theta_init, robust=True,
        lambda_anchor=float(gcfg["g3_upstream"]["lambda_anchor"]),
        n_robust=int(gcfg["g3_upstream"]["n_robust"]),
        huber_scale=float(gcfg["robust"]["huber_scale"]),
        ridge=float(gcfg["robust"]["ridge"]), rigid_control=False, D_fit=D_fit)
    th, recs, _ = robust_refit(
        o.source_xy, g3["theta"], g3["pi"], g3["pi_coarse"],
        o.target_xy, o.target_halfwidth, frozen["c_xy"], frozen["c_hw"],
        cfg, D_fit, theta_init=None, lambda_anchor=0.0,
        n_iter=int(gcfg["robust"]["n_iter"]),
        huber_scale=float(gcfg["robust"]["huber_scale"]),
        ridge=float(gcfg["robust"]["ridge"]),
        max_backtracks=int(gcfg["robust"]["max_backtracks"]),
        eta_init=float(gcfg["robust"]["eta_init"]), rigid=True)
    return dict(pred=((th[1:] @ o.source_xy.T).T + th[0]).detach().cpu().numpy(),
                theta=th.detach().cpu().numpy(),
                pi=g3["pi"].detach().cpu().numpy(),
                pi_coarse=g3["pi_coarse"].detach().cpu().numpy(),
                tail_theta=th.detach().cpu().numpy())


def main():
    ap_cfg = yaml.safe_load(open("configs/r2_ablation.yaml", encoding="utf-8"))
    cfg = ap_cfg
    out = os.path.join(cfg["out"], "unit_check.json")
    os.makedirs(cfg["out"], exist_ok=True)
    _, p5 = load_p5_config(cfg["p5_config"])
    ex = load_extractor(cfg["feature_pca"])
    model, flags = load_model(cfg["model_ckpt"])
    entries_all = {}
    for ds, dcfg in cfg["datasets"].items():
        entries_all[ds] = [json.loads(l) for l in
                           open(dcfg["manifest"], encoding="utf-8") if l.strip()]

    g_dim = load_raw_observables(entries_all[list(entries_all)[0]][0]["dir"])["A_X"].shape[1]
    head, head_ck = load_head(cfg["head_ckpt"], cfg["head_mode"], model.eps,
                              g_dim, DEV)

    report = {"protocol": "coordinate_unit_check", "scales": [0.1, 1.0, 10.0],
              "selection": "first pair of each manifest, manifest order",
              "truth_read": False, "flags": flags, "datasets": {}}
    for ds, entries in entries_all.items():
        e = entries[0]
        pid = e["pair_id"]
        raw = load_raw_observables(e["dir"])
        i0 = pca_mnn_init(raw["A_xy"], raw["A_X"], raw["B_xy"], raw["B_Y"],
                          raw["genes"], seed=int(cfg["init"]["seed"]),
                          pca_k=int(cfg["init"]["pca_k"]),
                          num_mnn=int(cfg["init"]["num_mnn"]),
                          stair_vendor=cfg["stair_vendor"])
        th0 = np.asarray(i0["theta_init"], dtype=np.float64)
        o1, fc, clat = None, None, None
        res = {}
        for s in (0.1, 1.0, 10.0):
            o, cv, fc, meta, clat = build_observation(e["dir"], ex)
            o_s, cl_s = scaled_obs(o, clat, s)
            th = th0.copy()
            th[0] = th[0] * s                     # only the translation scales
            r = run_chain(model, head, p5, cfg, o_s, fc, cl_s, th)
            r["pred_unscaled"] = r["pred"] / s
            r["theta_unscaled"] = r["theta"].copy()
            r["theta_unscaled"][0] = r["theta_unscaled"][0] / s
            res[s] = r
            if s == 1.0:
                data_scale = float(np.abs(o.target_xy.cpu().numpy()).max())
        base = res[1.0]
        rows = {}
        for s in (0.1, 10.0):
            r = res[s]
            dp = np.abs(r["pred_unscaled"] - base["pred_unscaled"])
            scale = float(np.abs(base["pred_unscaled"]).max())
            rows[str(s)] = {
                "pred_max_abs_diff": float(dp.max()),
                "pred_mean_abs_diff": float(dp.mean()),
                "pred_max_rel": float(dp.max() / max(scale, 1e-12)),
                "pi_max_abs_diff": float(np.abs(r["pi"] - base["pi"]).max()),
                "pi_coarse_max_abs_diff": float(np.abs(r["pi_coarse"]
                                                       - base["pi_coarse"]).max()),
                "theta_lin_max_abs_diff": float(np.abs(
                    r["theta_unscaled"][1:] - base["theta_unscaled"][1:]).max()),
                "theta_trans_max_abs_diff": float(np.abs(
                    r["theta_unscaled"][0] - base["theta_unscaled"][0]).max()),
            }
        report["datasets"][ds] = {"pair_id": pid,
                                  "coordinate_scale_of_data": data_scale,
                                  "relative": rows}
        print(ds, pid, json.dumps(rows, indent=1))
    json.dump(report, open(out, "w", encoding="utf-8"), ensure_ascii=False,
              indent=1, default=str)
    print("UNIT_CHECK_DONE ->", out)


if __name__ == "__main__":
    main()
