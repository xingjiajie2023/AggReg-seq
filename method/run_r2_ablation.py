#!/usr/bin/env python
"""R2 component ablation (batch 1): inference-only, frozen weights.

Full method = frozen R2:
    PCA-MNN init -> G3 upstream (B2 + robust affine + pose anchor 0.1)
                 -> final rigid robust tail (5 IRLS, lambda_anchor=0)

One module is removed per arm (A1..A8 in configs/r2_ablation.yaml); the rest of
the chain is recomputed on its own state, never patched onto the Full plan.
Truth (`supervision.npz`) is NEVER opened here; scoring lives in
eval_r2_ablation.py, a separate process.

Cache reuse is allowed ONLY for arms whose definition IS the cached product:
  Full_R2        <- existing R2 payload (dev: rigid_followup, embryo2: frozen)
  wo_rigid_tail  <- existing G3 / G3up payload (R2 minus the final rigid tail)
  I0             <- existing I0 payload (reference row, not a removal)
Every reuse verifies that the source config's model/head/p5-config hashes equal
this config's, and records the source path + sha256 prefix in the payload.

  python -u run_r2_ablation.py --datasets dev,embryo2 --arms all
  python -u run_r2_ablation.py --datasets dev --arms Full_R2,wo_B2 --pairs <id> \
      --out outputs/ablation_r2_v1/_interface_check --no-skip
"""
from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np
import torch
import yaml

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
torch.use_deterministic_algorithms(True)

from aggreg.data.feature_pca import load_extractor
from aggreg.geometry_refine import (Trajectory, pca_mnn_init,
                                    prepare_frozen_init, robust_refit,
                                    solve_pair_geometry)
from aggreg.models.geometry import CenterGeometry
from aggreg.ops import apply_affine
from eval_p5 import load_config as load_p5_config, load_head, load_model
from run_p3 import build_observation
from run_ntre_geometry import (coords, load_raw_observables, npz_safe, sha16)

DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")

ARMS = ["Full_R2", "wo_B2", "wo_multiview", "wo_molecular_cost_feedback",
        "wo_MNN_init", "wo_robust_weights", "wo_pose_anchor",
        "wo_rigid_tail", "center_geometry"]
REFERENCE = ["I0"]          # reported alongside, NOT a single-module removal
REUSE_ARMS = ("Full_R2", "wo_rigid_tail", "I0")

# Explicit switch map: every arm sets exactly the flags it is named after.
SWITCHES = {
    "Full_R2": {},
    "wo_B2": {"use_b2": False},
    "wo_multiview": {"use_coarse": False},
    "wo_molecular_cost_feedback": {"molecular_feedback": False},
    "wo_MNN_init": {"use_mnn": False, "pose_ref_native": True},
    "wo_robust_weights": {"robust_weights": False},
    "wo_pose_anchor": {"pose_anchor_off": True},
    "wo_rigid_tail": {"rigid_tail": False},
    "center_geometry": {"center_geometry": True},
    "I0": {"reference_only": True},
}

# BUDGET CONTROL ONLY (section 6 of the brief): fine-only with enough outer
# rounds to reach the SAME number of OT calls as Full R2 (3 native + 7 = 10).
# It is NOT part of the nine-row single-module table and is run into its own
# output directory. Equal OT count is not equal compute.
EXTRA = {"wo_multiview_7rounds": {"use_coarse": False, "rounds": 7}}


def load_npz(path):
    if not os.path.isfile(path):
        raise FileNotFoundError(path)
    return dict(np.load(path, allow_pickle=False))


def verify_reuse(cfg, ds_cfg, arm):
    """The reused payload must come from the SAME frozen assets."""
    src_cfg_path = ds_cfg["source_config"]
    src = yaml.safe_load(open(src_cfg_path, encoding="utf-8"))
    checks = {}
    for key in ("model_ckpt", "head_ckpt", "p5_config", "feature_pca"):
        a = sha16(cfg[key])
        b = sha16(src[key]) if src.get(key) else None
        checks[key] = {"ablation": a, "source": b, "equal": a == b}
    if src.get("head_mode") not in (None, cfg["head_mode"]):
        raise SystemExit(f"{arm}/{ds_cfg['name']}: head_mode mismatch "
                         f"{src.get('head_mode')} != {cfg['head_mode']}")
    bad = [k for k, v in checks.items() if not v["equal"]]
    if bad:
        raise SystemExit(f"{arm}/{ds_cfg['name']}: reuse forbidden, frozen "
                         f"assets differ: {bad}")
    return {"source_config": src_cfg_path,
            "source_config_sha16": sha16(src_cfg_path), "checks": checks}


def copy_reuse(arm, ds, pid, src_dir, out_root, prov):
    src = os.path.join(src_dir, pid, "predictions.npz")
    if not os.path.isfile(src):
        raise SystemExit(f"missing reuse payload {src}")
    z = load_npz(src)
    payload = {k: v for k, v in z.items()}
    if arm == "wo_rigid_tail":
        reuse_audit = {"reused": True, "switches": {"rigid_tail": False},
                       "solver": {}, "tail": {"tail_steps": 0,
                                              "note": "no rigid tail by "
                                                      "definition (G3 pose)"}}
    elif arm == "Full_R2":
        reuse_audit = {"reused": True, "switches": {"rigid_tail": True},
                       "solver": {}, "tail": {"tail_steps": None}}
    else:
        reuse_audit = {"reused": True, "switches": {}, "solver": {},
                       "tail": {"tail_steps": None}}
    payload.update(dict(
        audit_json=reuse_audit,
        arm=np.array(arm), dataset=np.array(ds), pair_id=np.array(pid),
        group=np.array(arm), reused=np.array(True),
        reused_from=np.array(os.path.abspath(src)),
        reused_sha16=np.array(sha16(src)),
        reuse_note=np.array(prov["note"]),
        source_config_sha16=np.array(prov["source_config_sha16"]),
        arm_switches_json={},
    ))
    pd = os.path.join(out_root, "predictions", arm, ds, pid)
    ld = os.path.join(out_root, "logs")
    os.makedirs(pd, exist_ok=True)
    os.makedirs(ld, exist_ok=True)
    np.savez_compressed(os.path.join(pd, "predictions.npz"), **npz_safe(payload))
    rec = {"arm": arm, "dataset": ds, "pair_id": pid, "reused": True,
           "reused_from": os.path.abspath(src), "reused_sha16": sha16(src),
           "note": prov["note"], "checks": prov["checks"],
           "truth_read_by_runner": False}
    with open(os.path.join(ld, f"{arm}__{ds}__{pid}.json"), "w",
              encoding="utf-8") as f:
        json.dump(rec, f, ensure_ascii=False, indent=1, default=str)
    return rec


def run_arm_pair(arm, ds, pid, entry, model, head, cfg, gcfg, o, fc, clat,
                 raw, i0, out_root):
    sw = dict(SWITCHES.get(arm, {}), **EXTRA.get(arm, {}))
    if "rounds" in sw:
        cfg = dict(cfg, rounds=int(sw["rounds"]))
    rcfg = gcfg["robust"]
    use_mnn = sw.get("use_mnn", True)
    theta_init = np.asarray(i0["theta_init"]) if (use_mnn and i0) else None
    lam3 = (0.0 if sw.get("pose_anchor_off")
            else float(gcfg["g3_upstream"]["lambda_anchor"]))
    center = bool(sw.get("center_geometry", False))

    # A8 replaces the geometry backend for the WHOLE arm (prepare, loop, tail),
    # so no path can silently keep the rectangle geometry.
    geom_backend, geom_orig = None, model.geometry
    if center:
        geom_backend = CenterGeometry(ridge=getattr(geom_orig, "ridge", 1e-5))
        model.geometry = geom_backend

    src = o.source_xy
    n = o.source_counts.shape[0]
    m = o.target_counts.shape[0]
    D = float(json.load(open(os.path.join(entry["dir"], "meta.json")))["diag"])

    t_init0 = time.perf_counter()
    frozen = prepare_frozen_init(
        model, o, fc, clat, cfg, theta_init=theta_init,
        molecular_feedback=sw.get("molecular_feedback", True),
        use_coarse=sw.get("use_coarse", True))
    D_fit = float(frozen["ls"])
    c_xy, c_hw = frozen["c_xy"], frozen["c_hw"]
    init_s = 0.0 if not use_mnn else float(gcfg["_init_s"])

    tr = Trajectory()
    tr.add("I_orig", src.detach().cpu().numpy(), step_kind="original")
    if theta_init is not None:
        tr.add("I0", coords(theta_init, src), step_kind="pca_mnn_init")

    t0 = time.perf_counter()
    g3 = solve_pair_geometry(
        model, o, fc, head, cfg, coarse_lattice=clat, frozen=frozen,
        init_transform=theta_init, robust=True, lambda_anchor=lam3,
        n_robust=int(gcfg["g3_upstream"]["n_robust"]),
        huber_scale=float(rcfg["huber_scale"]), ridge=float(rcfg["ridge"]),
        rigid_control=False, traj=tr, D_fit=D_fit,
        use_b2=sw.get("use_b2", True),
        use_coarse=sw.get("use_coarse", True),
        molecular_feedback=sw.get("molecular_feedback", True),
        pose_ref_native=sw.get("pose_ref_native", False),
        robust_weights=sw.get("robust_weights", True),
        center_geometry=center)
    up_wall = time.perf_counter() - t0
    geom_updates = int(g3["geometry_updates"])

    geom_name = type(model.geometry).__name__     # backend actually used
    tail_wall = 0.0
    tail_recs, tail_aux = [], {}
    if sw.get("rigid_tail", True):
        t1 = time.perf_counter()
        th, tail_recs, tail_aux = robust_refit(
            src, g3["theta"], g3["pi"], g3["pi_coarse"],
            o.target_xy, o.target_halfwidth, c_xy, c_hw, cfg, D_fit,
            theta_init=None,
            lambda_anchor=float(rcfg["lambda_anchor"]),
            n_iter=int(rcfg["n_iter"]),
            huber_scale=float(rcfg["huber_scale"]),
            ridge=float(rcfg["ridge"]),
            max_backtracks=int(rcfg["max_backtracks"]),
            eta_init=float(rcfg["eta_init"]), rigid=bool(rcfg["rigid"]),
            traj=tr, step_prefix="rigid",
            robust_weights=sw.get("robust_weights", True),
            center_geometry=center)
        tail_wall = time.perf_counter() - t1
        geom_updates += len(tail_recs)
        if center:
            model.geometry = geom_orig
        pred_warp = coords(th, src)
        theta_final = th.detach().cpu().numpy()
        theta_start = g3["theta"].detach().cpu().numpy()
        tail_audit = {"rigid_tail": True, "tail_steps": len(tail_recs),
                      "tail_huber_min": float(min(r["huber_fine_min"]
                                                  for r in tail_recs)),
                      "tail_conf_min": float(tail_recs[-1]["conf_fine_mean"])}
    else:
        if center:
            model.geometry = geom_orig
        pred_warp = g3["pred_xy_warp"].detach().cpu().numpy().astype(np.float64)
        theta_final = g3["theta"].detach().cpu().numpy()
        theta_start = theta_final
        tail_audit = {"rigid_tail": False, "tail_steps": 0,
                      "tail_huber_min": None, "tail_conf_min": None}

    opt_audit = {
        "use_b2": sw.get("use_b2", True),
        "use_coarse": sw.get("use_coarse", True),
        "molecular_feedback": sw.get("molecular_feedback", True),
        "use_mnn": use_mnn,
        "lambda_anchor_upstream": lam3,
        "robust_weights": sw.get("robust_weights", True),
        "center_geometry": center,
        "geometry_backend": geom_name,
    }
    audit = {"switches": opt_audit, "solver": g3["audit"], "tail": tail_audit,
             "init_transform_applied": theta_init is not None,
             "pose_reference": g3["audit"]["pose_reference"],
             "n_b2_weight": float(g3["n_hat"].detach().sum().item()),
             "n_anchors": int(i0["n_anchors"]) if i0 else 0}

    payload = dict(
        arm=arm, dataset=ds, group=arm, pair_id=pid,
        pred_xy_warp=pred_warp,
        pred_xy_transport=g3["pred_xy_transport"].detach().cpu().numpy().astype(np.float64),
        theta=theta_final, theta_start=theta_start,
        pi=g3["pi"].detach().cpu().numpy().astype(np.float32),
        pi_coarse=(g3["pi_coarse"].detach().cpu().numpy().astype(np.float32)
                   if g3["pi_coarse"] is not None
                   else np.full((1, 1), np.nan, dtype=np.float32)),
        n_hat=g3["n_hat"].detach().cpu().numpy(),
        n_hat_coarse=g3["n_hat_coarse"].detach().cpu().numpy(),
        source_xy=src.detach().cpu().numpy().astype(np.float64),
        target_xy=o.target_xy.detach().cpu().numpy(),
        target_halfwidth=o.target_halfwidth.detach().cpu().numpy(),
        coord_diag=np.array([D]), mask=np.ones(n, dtype=bool),
        spot_ids=np.arange(m), source_ids=np.asarray(o.source_ids),
        coarse_parent=np.asarray(frozen["coarse_view"]["parent"]),
        coarse_xy=np.asarray(frozen["coarse_view"]["xy"]),
        coarse_halfwidth=np.asarray(c_hw.detach().cpu().numpy()),
        N=np.array([n]), M=np.array([m]), D_fit=np.array([D_fit]),
        ot_calls=np.array([g3["ot_calls"]]),
        ot_calls_tail=np.array([0]),
        geometry_updates=np.array([geom_updates]),
        backtracks=np.array([sum(r["backtracks"] for r in g3["rounds"])
                             + sum(r["backtracks"] for r in tail_recs)]),
        walltime_s=np.array([up_wall + tail_wall]),
        upstream_wall_s=np.array([up_wall]),
        tail_wall_s=np.array([tail_wall]),
        init_compute_s=np.array([init_s]),
        end_to_end_s=np.array([init_s + up_wall + tail_wall]),
        lambda_anchor_upstream=np.array([lam3]),
        lambda_anchor_tail=np.array([float(rcfg["lambda_anchor"])]),
        rounds_json=g3["rounds"], robust_records_json=tail_recs,
        upstream_robust_records_json=g3["robust_records"],
        audit_json=audit, arm_switches_json=opt_audit,
        reused=np.array(False),
        config_json={k: v for k, v in gcfg.items() if not k.startswith("_")},
    )
    for k, v in g3["aux_weights"].items():
        payload[f"upstream_weights_{k}"] = v
    for k, v in tail_aux.items():
        payload[f"tail_weights_{k}"] = v
    payload.update(tr.as_payload())

    pd = os.path.join(out_root, "predictions", arm, ds, pid)
    ld = os.path.join(out_root, "logs")
    os.makedirs(pd, exist_ok=True)
    os.makedirs(ld, exist_ok=True)
    np.savez_compressed(os.path.join(pd, "predictions.npz"), **npz_safe(payload))
    rec = {"arm": arm, "dataset": ds, "pair_id": pid, "reused": False,
           "audit": audit, "ot_calls": g3["ot_calls"],
           "geometry_updates": geom_updates,
           "walltime_s": up_wall + tail_wall,
           "end_to_end_s": init_s + up_wall + tail_wall,
           "theta_start": theta_start.tolist(),
           "theta_final": theta_final.tolist(),
           "rounds": g3["rounds"], "tail_records": tail_recs,
           "truth_read_by_runner": False}
    with open(os.path.join(ld, f"{arm}__{ds}__{pid}.json"), "w",
              encoding="utf-8") as f:
        json.dump(rec, f, ensure_ascii=False, indent=1, default=str)
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/r2_ablation.yaml")
    ap.add_argument("--out", default=None)
    ap.add_argument("--datasets", default="dev,embryo2")
    ap.add_argument("--arms", default="all")
    ap.add_argument("--pairs", default="all")
    ap.add_argument("--no-skip", action="store_true")
    ap.add_argument("--force-compute", action="store_true",
                    help="recompute Full_R2 through the new switches instead "
                         "of copying the cache (interface check only)")
    args = ap.parse_args()

    gcfg = yaml.safe_load(open(args.config, encoding="utf-8"))
    out_root = args.out or gcfg["out"]
    os.makedirs(out_root, exist_ok=True)

    arms = (ARMS + REFERENCE if args.arms == "all"
            else [a.strip() for a in args.arms.split(",") if a.strip()])
    unknown = [a for a in arms if a not in ARMS + REFERENCE + list(EXTRA)]
    if unknown:
        raise SystemExit(f"unknown arms {unknown}")
    ds_names = [d.strip() for d in args.datasets.split(",") if d.strip()]

    _, cfg = load_p5_config(gcfg["p5_config"])
    ex = load_extractor(gcfg["feature_pca"])
    gcfg["_ex"] = ex
    model, flags = load_model(gcfg["model_ckpt"])

    datasets = {}
    for name in ds_names:
        ds_cfg = dict(gcfg["datasets"][name])
        ds_cfg["name"] = name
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
              "ablation_config": sha16(args.config)}
    run_record = {"protocol": gcfg["protocol"], "created": gcfg["created"],
                  "arms": arms, "reference_rows": REFERENCE,
                  "datasets": {k: {"manifest": v[0]["manifest"],
                                   "n_pairs": len(v[1]),
                                   "pairs": [e["pair_id"] for e in v[1]]}
                               for k, v in datasets.items()},
                  "switches": {a: dict(SWITCHES.get(a, {}), **EXTRA.get(a, {}))
                               for a in arms},
                  "seed": gcfg["seed"], "device": str(DEV), "flags": flags,
                  "head_step": head_ck["step"], "hashes": hashes,
                  "p5_cfg": cfg, "g3_lambda_anchor":
                  gcfg["g3_upstream"]["lambda_anchor"],
                  "rigid_tail": gcfg["robust"],
                  "truth_read_by_runner": False, "torch": torch.__version__}
    with open(os.path.join(out_root, "run_record.json"), "w",
              encoding="utf-8") as f:
        json.dump(run_record, f, ensure_ascii=False, indent=1, default=str)

    print(f"[ablation] out={out_root} arms={len(arms)} "
          f"datasets={ds_names} device={DEV}", flush=True)

    for name, (ds_cfg, entries) in datasets.items():
        for arm in arms:
            for e in entries:
                pid = e["pair_id"]
                dst = os.path.join(out_root, "predictions", arm, name, pid,
                                   "predictions.npz")
                if os.path.isfile(dst) and not args.no_skip:
                    continue
                t0 = time.perf_counter()
                if arm in REUSE_ARMS and not (args.force_compute
                                              and arm == "Full_R2"):
                    prov = verify_reuse(gcfg, ds_cfg, arm)
                    if arm == "Full_R2":
                        prov["note"] = ("complete frozen R2 payload, produced "
                                        "by the locked config; not recomputed")
                    elif arm == "wo_rigid_tail":
                        prov["note"] = ("G3 upstream accepted affine pose = R2 "
                                        "without the final rigid tail")
                    else:
                        prov["note"] = "PCA-MNN init only (reference row)"
                    copy_reuse(arm, name, pid, ds_cfg["reuse"][arm],
                               out_root, prov)
                    print(f"[{name}/{arm}/{pid}] reused "
                          f"({time.perf_counter()-t0:.2f}s)", flush=True)
                    continue

                raw = load_raw_observables(e["dir"])
                ti = time.perf_counter()
                _sw = dict(SWITCHES.get(arm, {}), **EXTRA.get(arm, {}))
                if _sw.get("use_mnn", True):
                    i0 = pca_mnn_init(raw["A_xy"], raw["A_X"], raw["B_xy"],
                                      raw["B_Y"], raw["genes"],
                                      seed=int(gcfg["init"]["seed"]),
                                      pca_k=int(gcfg["init"]["pca_k"]),
                                      num_mnn=int(gcfg["init"]["num_mnn"]),
                                      stair_vendor=gcfg["stair_vendor"])
                    gcfg["_init_s"] = time.perf_counter() - ti
                else:
                    i0, gcfg["_init_s"] = None, 0.0
                o, cv, fc, meta, clat = build_observation(e["dir"], ex)
                run_arm_pair(arm, name, pid, e, model, head, cfg, gcfg, o, fc,
                             clat, raw, i0, out_root)
                print(f"[{name}/{arm}/{pid}] done "
                      f"({time.perf_counter()-t0:.2f}s)", flush=True)
    print("ABLATION_RUNNER_DONE", flush=True)


if __name__ == "__main__":
    main()
