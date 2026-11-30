#!/usr/bin/env python
"""P0 ablation runner: C3 with the robust re-weightings removed.

Only one thing changes relative to the frozen C3 main method:

    robust_weights=False

i.e. the entropy-confidence weight c_i and the Huber weight w_i are replaced by
1 in BOTH the upstream shared-affine IRLS and the final 5-step rigid tail. The
geometric objective (centre-point projection targets, spot-width Huber scale,
pose anchor) is unchanged; the plan is nevertheless re-inferred because the
geometry cost of the next round depends on the accepted pose.

Everything else is frozen C3: centre geometry, fine view only, molecular
feedback, B2 edge_zerores, 3 warm-start rounds, 3 P3 rounds, 5 upstream robust
fits per round, upstream pose anchor 0.1, 5 final rigid fits with anchor 0.

Truth (`supervision.npz`) is NEVER opened here; scoring is
eval_no_robust_conf.py.

  python -u run_no_robust_conf.py --datasets dev,embryo2
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import time

import numpy as np
import torch
import yaml

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
torch.use_deterministic_algorithms(True)

from aggreg.data.feature_pca import load_extractor
from aggreg.geometry_refine import (pca_mnn_init, prepare_frozen_init,
                                   robust_refit, solve_pair_geometry)
from aggreg.models.geometry import CenterGeometry
from eval_p5 import load_config as load_p5_config, load_head, load_model
from run_p3 import build_observation
from run_ntre_geometry import (coords, load_raw_observables, npz_safe, sha16)

DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")

ARM = "C3_no_robust_conf"


def write_payload(out_root, ds, pid, payload, record):
    pd = os.path.join(out_root, "predictions", ARM, ds, pid)
    os.makedirs(pd, exist_ok=True)
    np.savez_compressed(os.path.join(pd, "predictions.npz"), **npz_safe(payload))
    ld = os.path.join(out_root, "logs")
    os.makedirs(ld, exist_ok=True)
    with open(os.path.join(ld, f"{ARM}__{ds}__{pid}.json"), "w",
              encoding="utf-8") as f:
        json.dump(record, f, ensure_ascii=False, indent=1, default=str)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/no_robust_conf.yaml")
    ap.add_argument("--out", default=None)
    ap.add_argument("--datasets", default="dev,embryo2")
    ap.add_argument("--pairs", default="all")
    ap.add_argument("--no-skip", action="store_true")
    args = ap.parse_args()

    gcfg = yaml.safe_load(open(args.config, encoding="utf-8"))
    out_root = args.out or gcfg["out"]
    os.makedirs(out_root, exist_ok=True)
    fx = gcfg["fixed"]
    robust_weights = bool(fx["robust_weights"])

    _, base_cfg = load_p5_config(gcfg["p5_config"])
    ex = load_extractor(gcfg["feature_pca"])
    model, flags = load_model(gcfg["model_ckpt"])

    ds_names = [d.strip() for d in args.datasets.split(",") if d.strip()]
    datasets = {}
    for name in ds_names:
        ds_cfg = dict(gcfg["datasets"][name])
        entries = [json.loads(l) for l in open(ds_cfg["manifest"],
                                              encoding="utf-8") if l.strip()]
        if args.pairs != "all":
            want = set(args.pairs.split(","))
            entries = [e for e in entries if e["pair_id"] in want]
        if not entries:
            raise SystemExit(f"{name}: no pairs selected")
        datasets[name] = (ds_cfg, entries)

    g_dim = load_raw_observables(datasets[ds_names[0]][1][0]["dir"])["A_X"].shape[1]
    head, head_ck = load_head(gcfg["head_ckpt"], gcfg["head_mode"],
                              model.eps, g_dim, DEV)

    hashes = {"model_ckpt": sha16(gcfg["model_ckpt"]),
              "head_ckpt": sha16(gcfg["head_ckpt"]),
              "p5_config": sha16(gcfg["p5_config"]),
              "feature_pca": sha16(gcfg["feature_pca"]),
              "arm_config": sha16(args.config)}
    run_record = {"protocol": gcfg["protocol"], "created": str(gcfg["created"]),
                  "arm": ARM,
                  "only_change_vs_C3": "robust_weights=False (entropy "
                                        "confidence and Huber weights set to 1 "
                                        "in upstream IRLS and in the rigid tail)",
                  "datasets": {k: {"manifest": v[0]["manifest"],
                                   "n_pairs": len(v[1]),
                                   "pairs": [e["pair_id"] for e in v[1]]}
                               for k, v in datasets.items()},
                  "fixed": fx, "hashes": hashes, "head_step": head_ck["step"],
                  "flags": flags, "seed": gcfg["seed"], "device": str(DEV),
                  "torch": torch.__version__, "truth_read_by_runner": False}
    with open(os.path.join(out_root, "run_record.json"), "w",
              encoding="utf-8") as f:
        json.dump(run_record, f, ensure_ascii=False, indent=1, default=str)

    print(f"[nrc] out={out_root} datasets={ds_names} device={DEV}", flush=True)
    status = []
    for name, (ds_cfg, entries) in datasets.items():
        for e in entries:
            pid = e["pair_id"]
            t_pair = time.perf_counter()
            dst = os.path.join(out_root, "predictions", ARM, name, pid,
                               "predictions.npz")
            if os.path.isfile(dst) and not args.no_skip:
                print(f"[{name}/{pid}] cached", flush=True)
                continue
            raw = load_raw_observables(e["dir"])
            t0 = time.perf_counter()
            i0 = pca_mnn_init(raw["A_xy"], raw["A_X"], raw["B_xy"], raw["B_Y"],
                              raw["genes"], seed=int(gcfg["init"]["seed"]),
                              pca_k=int(gcfg["init"]["pca_k"]),
                              num_mnn=int(gcfg["init"]["num_mnn"]),
                              stair_vendor=gcfg["stair_vendor"])
            init_s = time.perf_counter() - t0
            theta_init = np.asarray(i0["theta_init"], dtype=np.float64)
            o, cv, fc, meta, clat = build_observation(e["dir"], ex)
            D = float(meta["diag"])

            geom_orig = model.geometry
            model.geometry = CenterGeometry(ridge=getattr(geom_orig, "ridge",
                                                         1e-5))
            try:
                t_frz = time.perf_counter()
                frozen = prepare_frozen_init(
                    model, o, fc, clat, base_cfg, theta_init=theta_init,
                    molecular_feedback=True, use_coarse=False)
                prep_wall = time.perf_counter() - t_frz
                D_fit = float(frozen["ls"])
                c_xy, c_hw = frozen["c_xy"], frozen["c_hw"]

                t_up = time.perf_counter()
                g3 = solve_pair_geometry(
                    model, o, fc, head, base_cfg, coarse_lattice=clat,
                    frozen=frozen, init_transform=theta_init, robust=True,
                    lambda_anchor=float(fx["lambda_anchor_upstream"]),
                    n_robust=int(fx["n_robust_upstream"]),
                    huber_scale=1.5, ridge=float(fx["tail_ridge"]),
                    rigid_control=False, D_fit=D_fit, use_b2=True,
                    use_coarse=False, molecular_feedback=True,
                    pose_ref_native=False, robust_weights=robust_weights,
                    center_geometry=True, beta_feedback=1.0, alpha_b2=1.0)
                up_wall = time.perf_counter() - t_up

                t_tail = time.perf_counter()
                th, tail_recs, tail_aux = robust_refit(
                    o.source_xy, g3["theta"], g3["pi"], None,
                    o.target_xy, o.target_halfwidth, c_xy, c_hw, base_cfg,
                    D_fit, theta_init=None,
                    lambda_anchor=float(fx["lambda_anchor_tail"]),
                    n_iter=int(fx["n_iter_tail"]), huber_scale=1.5,
                    ridge=float(fx["tail_ridge"]),
                    max_backtracks=int(fx["max_backtracks"]),
                    eta_init=float(fx["eta_init"]), rigid=bool(fx["tail_rigid"]),
                    robust_weights=robust_weights, center_geometry=True)
                tail_wall = time.perf_counter() - t_tail

                src = o.source_xy.detach().cpu().numpy()
                audit = dict(g3["audit"])
                audit["tail"] = {"rigid_tail": True,
                                 "tail_steps": len(tail_recs),
                                 "tail_huber_min": float(min(
                                     r["huber_fine_min"] for r in tail_recs))}
                audit["switches"] = {
                    "center_geometry": True,
                    "geometry_backend": "CenterGeometry",
                    "use_coarse": False, "rigid_tail": True, "use_b2": True,
                    "molecular_feedback": True,
                    "robust_weights": robust_weights,
                }
                audit["switch_audit"] = {
                    "center_geometry": True, "use_coarse": False,
                    "p3_rounds": int(base_cfg["rounds"]), "warm_start_rounds": 3,
                    "beta_feedback": 1.0, "alpha_b2": 1.0,
                    "lam_trust": float(base_cfg["lam_trust"]),
                    "huber_scale": 1.5,
                    "lambda_anchor_upstream": float(fx["lambda_anchor_upstream"]),
                    "lambda_anchor_tail": float(fx["lambda_anchor_tail"]),
                    "robust_weights": robust_weights,
                }
                payload = dict(
                    dataset=np.array(name), pair_id=np.array(pid),
                    pred_xy_warp=np.asarray(coords(th, o.source_xy),
                                            dtype=np.float64),
                    theta=th.detach().cpu().numpy().astype(np.float64),
                    pred_I0=np.asarray(coords(theta_init, o.source_xy),
                                       dtype=np.float64),
                    pi=g3["pi"].detach().cpu().numpy().astype(np.float32),
                    pred_xy_transport=g3["pred_xy_transport"].detach().cpu()
                    .numpy().astype(np.float64),
                    source_xy=src.astype(np.float64),
                    target_xy=o.target_xy.detach().cpu().numpy(),
                    target_halfwidth=o.target_halfwidth.detach().cpu().numpy(),
                    n_hat=g3["n_hat"].detach().cpu().numpy(),
                    coord_diag=np.array([D]),
                    spot_ids=np.arange(o.target_counts.shape[0]),
                    source_ids=np.asarray(o.source_ids),
                    N=np.array([o.source_counts.shape[0]]),
                    M=np.array([o.target_counts.shape[0]]),
                    D_fit=np.array([D_fit]),
                    ot_calls=np.array([g3["ot_calls"]]),
                    geometry_updates=np.array([g3["geometry_updates"]
                                               + len(tail_recs)]),
                    walltime_s=np.array([up_wall + tail_wall]),
                    tail_wall_s=np.array([tail_wall]),
                    prep_wall_s=np.array([prep_wall]),
                    init_compute_s=np.array([init_s]),
                    end_to_end_s=np.array([init_s + prep_wall + up_wall
                                           + tail_wall]),
                    incremental_wall_s=np.array([prep_wall + up_wall
                                                 + tail_wall]),
                    rounds_json=g3["rounds"], tail_records_json=tail_recs,
                    audit_json=np.array(json.dumps(audit, ensure_ascii=False,
                                                   default=str)),
                    reused=np.array(False),
                    cache_read_s=np.array(0.0),
                    config_json={k: v for k, v in base_cfg.items()})
                write_payload(out_root, name, pid, payload, {
                    "arm": ARM, "dataset": name, "pair_id": pid,
                    "robust_weights": robust_weights,
                    "ot_calls": int(g3["ot_calls"]),
                    "geometry_updates": int(g3["geometry_updates"]
                                            + len(tail_recs)),
                    "walltime_s": up_wall + tail_wall,
                    "truth_read_by_runner": False})
                status.append({"dataset": name, "pair_id": pid,
                               "ot_calls": g3["ot_calls"],
                               "geometry_updates": g3["geometry_updates"]
                               + len(tail_recs),
                               "wall_s": time.perf_counter() - t_pair})
                print(f"[{name}/{pid}] ot={g3['ot_calls']} "
                      f"geom={g3['geometry_updates']+len(tail_recs)} "
                      f"{time.perf_counter()-t_pair:.2f}s", flush=True)
            finally:
                model.geometry = geom_orig

    if status:
        with open(os.path.join(out_root, "run_status.csv"), "w", newline="",
                  encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(status[0]))
            w.writeheader()
            w.writerows(status)
    print("[nrc] finished", flush=True)


if __name__ == "__main__":
    main()
