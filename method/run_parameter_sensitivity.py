#!/usr/bin/env python
"""One-factor-at-a-time parameter scan around the frozen C3 main method.

C3 is fixed: centre-point geometry, fine-only, molecular feedback, frozen B2,
robust shared affine with the upstream pose anchor, then the 5-step rigid tail.
Exactly one factor moves per run; every other value is the C3 default.

Design fixed in configs/param_case_v1.yaml BEFORE running:
  21 unique configurations (1 default + 5 factors x 4 non-default values)
  x 24 pairs = 504 unique configuration-task results.
  The 24 default rows are reused from the frozen C3 cache
  (outputs/center_combo_ablation_v1), after a forced recompute check.

Nothing here reads supervision.npz; scoring is eval_parameter_sensitivity.py.

  python -u run_parameter_sensitivity.py --datasets dev,embryo2
  python -u run_parameter_sensitivity.py --datasets dev \
      --pairs shift_n1024_f4-8_k0_p0001 --configs all --force-default \
      --out outputs/param_case_v1/_iface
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

C3_CACHE = "outputs/center_combo_ablation_v1/predictions/C3_center_fine_tail"

PARAM_ORDER = ["beta_feedback", "alpha_B2", "lam_trust", "huber_scale",
               "p3_rounds"]

# Where each factor actually enters the frozen solver. Written to disk as
# parameter_map.json before the first scan point runs.
PARAM_MAP = {
    "beta_feedback": {
        "config_key": "beta_feedback",
        "default": 1.0,
        "unit": "multiplier",
        "functions": ["aggreg.p3_inference.native_loop",
                      "aggreg.geometry_refine.solve_pair_geometry"],
        "cost_term": ("beta * softplus(alpha_t) * g_agg added to the fine "
                      "matching cost, from round 2 on, in the native warm "
                      "start AND in every P5 fine round"),
        "effective_path": ("native warm start -> P0/pi0/theta0 -> fine OT -> "
                           "shared affine -> rigid tail (P0 therefore moves "
                           "with beta, so the plan is re-inferred)"),
        "unchanged": ("expression cost c_feat, B2 delta_C, geometry cost, "
                      "trust region, acceptance terms other than the "
                      "feedback injection"),
        "note": ("NOT a training reconstruction-loss weight; beta=0 removes "
                 "only this injection, aggregation is still modelled through "
                 "the expression cost and the capacity head"),
    },
    "alpha_B2": {
        "config_key": "alpha_b2",
        "default": 1.0,
        "unit": "multiplier",
        "functions": ["aggreg.geometry_refine.solve_pair_geometry"],
        "cost_term": ("alpha_b2 * delta_C enters the fine matching cost and, "
                      "with the SAME factor, the linear acceptance term "
                      "w_delta_obj * (delta_fixed * pi).sum()"),
        "effective_path": "fine OT (all rounds) -> shared affine -> tail",
        "unchanged": ("capacity head / n_hat, feedback injection, "
                      "w_delta_obj itself, geometry cost"),
        "note": ("delta_C also perturbs the plan, so alpha_B2=0 is a full "
                 "re-inference, not a rescoring of the default plan"),
    },
    "lam_trust": {
        "config_key": "lam_trust",
        "default": 0.01,
        "unit": "weight",
        "functions": ["aggreg.geometry_refine.solve_pair_geometry"],
        "cost_term": ("lam_trust * KL(pi || P0_plan) in the log-domain "
                      "gradient added to the matching cost, and the same "
                      "weight in the acceptance objective"),
        "effective_path": "fine OT (all rounds) -> shared affine -> tail",
        "unchanged": "P0 source (native warm-start plan), plan units, scales",
        "note": "P0 is not recomputed; only the weight changes",
    },
    "huber_scale": {
        "config_key": "huber_scale",
        "default": 1.5,
        "unit": "threshold multiplier",
        "functions": ["aggreg.geometry_refine.region_projection",
                      "aggreg.geometry_refine.robust_refit"],
        "cost_term": ("delta_i = huber_scale * sum_j p_ij * ||half_width_j||; "
                      "used as the Huber threshold in BOTH the upstream "
                      "shared-affine IRLS and the final rigid tail"),
        "effective_path": ("upstream robust refit each round -> shared affine "
                           "-> accepted pose -> rigid tail"),
        "unchanged": ("entropy confidence weights, source masses, plan, "
                      "spot geometry"),
        "note": ("under centre-point geometry the projection target is the "
                 "spot CENTRE, so half-width enters only through delta; "
                 "huber_scale therefore does not move the target"),
    },
    "p3_rounds": {
        "config_key": "rounds",
        "default": 3,
        "unit": "outer rounds",
        "functions": ["aggreg.geometry_refine.solve_pair_geometry"],
        "cost_term": "number of P3 fine outer rounds (matching cost + shared fit)",
        "effective_path": ("native warm start stays at model.n_rounds=3; "
                           "OT = 3 + p3_rounds (fine only)"),
        "unchanged": "warm start rounds, rigid tail steps (5), every weight",
        "note": ("p3_rounds is a separate key from the warm-start round "
                 "count; the tail count is not touched"),
    },
}


def cid(param, value):
    s = f"{value:g}".replace(".", "p").replace("-", "m")
    return f"{param}__{s}"


def build_configs(params):
    """1 default + 5 x 4 non-default = 21 unique configurations."""
    out = [{"config_id": "default", "param": None, "value": None}]
    for p in PARAM_ORDER:
        d = float(params[p]["default"])
        for v in params[p]["grid"]:
            if abs(float(v) - d) < 1e-12:
                continue
            out.append({"config_id": cid(p, float(v)), "param": p,
                        "value": float(v)})
    return out


def apply_config(base_cfg, params, spec):
    """Return (cfg, kwargs) with exactly one factor moved."""
    cfg = dict(base_cfg)
    cfg["use_coarse_override"] = None
    kw = {"beta_feedback": 1.0, "alpha_b2": 1.0, "huber_scale": 1.5}
    p, v = spec["param"], spec["value"]
    if p == "beta_feedback":
        kw["beta_feedback"] = v
    elif p == "alpha_B2":
        kw["alpha_b2"] = v
    elif p == "lam_trust":
        cfg["lam_trust"] = v
    elif p == "huber_scale":
        kw["huber_scale"] = v
    elif p == "p3_rounds":
        cfg["rounds"] = int(round(v))
    return cfg, kw


def load_npz(p):
    return dict(np.load(p, allow_pickle=False))


def copy_default(ds, pid, out_root, c3_cache):
    """Reuse the frozen C3 payload for the default row (provenance kept)."""
    src = os.path.join(c3_cache, ds, pid, "predictions.npz")
    if not os.path.isfile(src):
        return None
    z = load_npz(src)
    audit = json.loads(str(z["audit_json"]))
    i0_xy = None
    try:
        steps = json.loads(str(z["steps_json"]))
        for st in steps:
            if st.get("step_kind") == "pca_mnn_init":
                i0_xy = np.asarray(z[f"traj_{st['index']:03d}"], dtype=np.float64)
                break
    except Exception:
        i0_xy = None
    payload = dict(
        dataset=np.array(ds), pair_id=np.array(pid),
        config_id=np.array("default"), param=np.array("none"),
        value=np.array(1.0),
        pred_xy_warp=np.asarray(z["pred_xy_warp"], dtype=np.float64),
        theta=np.asarray(z["theta"], dtype=np.float64),
        pred_I0=(i0_xy if i0_xy is not None
                 else np.asarray(z["pred_xy_warp"], dtype=np.float64)),
        pi=np.asarray(z["pi"], dtype=np.float32),
        pred_xy_transport=np.asarray(z["pred_xy_transport"],
                                     dtype=np.float64),
        source_xy=np.asarray(z["source_xy"], dtype=np.float64),
        target_xy=np.asarray(z["target_xy"], dtype=np.float64),
        target_halfwidth=np.asarray(z["target_halfwidth"], dtype=np.float64),
        n_hat=np.asarray(z["n_hat"], dtype=np.float64),
        coord_diag=np.asarray(z["coord_diag"], dtype=np.float64),
        spot_ids=np.asarray(z["spot_ids"]), source_ids=np.asarray(z["source_ids"]),
        N=np.asarray(z["N"]), M=np.asarray(z["M"]), D_fit=np.asarray(z["D_fit"]),
        ot_calls=np.array([audit.get("ot_calls", 6)]),
        geometry_updates=np.asarray(z["geometry_updates"]),
        walltime_s=np.asarray(z["walltime_s"]),
        tail_wall_s=np.asarray(z["tail_wall_s"]),
        init_compute_s=np.asarray(z.get("init_compute_s", 0.0)),
        end_to_end_s=np.asarray(z["end_to_end_s"]),
        audit_json=np.array(json.dumps(audit, ensure_ascii=False, default=str)),
        reused=np.array(True),
        reused_from=np.array(os.path.abspath(src)),
        reused_sha16=np.array(sha16(src)),
        cache_read_s=np.array(0.0),
        incremental_wall_s=np.array(0.0),
    )
    return payload


def write_payload(out_root, ds, pid, payload, record):
    pdir = os.path.join(out_root, "parameters")
    pd = os.path.join(pdir, "predictions", str(payload["config_id"]), ds, pid)
    os.makedirs(pd, exist_ok=True)
    np.savez_compressed(os.path.join(pd, "predictions.npz"),
                        **npz_safe(payload))
    ld = os.path.join(pdir, "logs")
    os.makedirs(ld, exist_ok=True)
    with open(os.path.join(ld, f"{payload['config_id']}__{ds}__{pid}.json"),
              "w", encoding="utf-8") as f:
        json.dump(record, f, ensure_ascii=False, indent=1, default=str)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/param_case_v1.yaml")
    ap.add_argument("--out", default=None)
    ap.add_argument("--datasets", default="dev,embryo2")
    ap.add_argument("--configs", default="all")
    ap.add_argument("--pairs", default="all")
    ap.add_argument("--no-skip", action="store_true")
    ap.add_argument("--force-default", action="store_true",
                    help="recompute the default row instead of copying the C3 "
                         "cache (used for the reproduction check)")
    args = ap.parse_args()

    gcfg = yaml.safe_load(open(args.config, encoding="utf-8"))
    out_root = args.out or gcfg["out"]
    os.makedirs(out_root, exist_ok=True)
    params = gcfg["params"]
    all_cfgs = build_configs(params)

    if args.configs == "all":
        cfgs = list(all_cfgs)
    else:
        want = {c.strip() for c in args.configs.split(",") if c.strip()}
        cfgs = [c for c in all_cfgs if c["config_id"] in want]
        missing = want - {c["config_id"] for c in cfgs}
        if missing:
            raise SystemExit(f"unknown config ids {sorted(missing)}")

    ds_names = [d.strip() for d in args.datasets.split(",") if d.strip()]
    _, base_cfg = load_p5_config(gcfg["p5_config"])
    ex = load_extractor(gcfg["feature_pca"])
    model, flags = load_model(gcfg["model_ckpt"])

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

    # ---- parameter map is written BEFORE any scan value is run ----------
    pmap = {"created": str(gcfg["created"]), "protocol": gcfg["protocol"],
            "default_config": "outputs/center_combo_ablation_v1/predictions/"
                              "C3_center_fine_tail",
            "factors": PARAM_MAP,
            "grids": {p: {"default": float(params[p]["default"]),
                          "values": [float(v) for v in params[p]["grid"]]}
                      for p in PARAM_ORDER},
            "n_unique_configs": len(all_cfgs),
            "config_ids": [c["config_id"] for c in all_cfgs]}
    os.makedirs(os.path.join(out_root, "parameters"), exist_ok=True)
    with open(os.path.join(out_root, "parameters", "parameter_map.json"), "w",
              encoding="utf-8") as f:
        json.dump(pmap, f, ensure_ascii=False, indent=1)

    # ---- config manifest ------------------------------------------------
    with open(os.path.join(out_root, "configs.csv"), "w", newline="",
              encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["config_id", "param", "value", "is_default", "beta_feedback",
                    "alpha_B2", "lam_trust", "huber_scale", "p3_rounds"])
        for c in all_cfgs:
            cfg, kw = apply_config(base_cfg, params, c)
            w.writerow([c["config_id"], c["param"] or "none",
                        "" if c["value"] is None else f"{c['value']:g}",
                        int(c["config_id"] == "default"), kw["beta_feedback"],
                        kw["alpha_b2"], cfg["lam_trust"], kw["huber_scale"],
                        int(cfg["rounds"])])

    hashes = {"model_ckpt": sha16(gcfg["model_ckpt"]),
              "head_ckpt": sha16(gcfg["head_ckpt"]),
              "p5_config": sha16(gcfg["p5_config"]),
              "feature_pca": sha16(gcfg["feature_pca"]),
              "param_config": sha16(args.config)}
    run_record = {"protocol": gcfg["protocol"], "created": str(gcfg["created"]),
                  "main_method": gcfg["main_method"], "seed": gcfg["seed"],
                  "datasets": {k: {"manifest": v[0]["manifest"],
                                   "n_pairs": len(v[1]),
                                   "pairs": [e["pair_id"] for e in v[1]]}
                               for k, v in datasets.items()},
                  "n_configs": len(cfgs), "config_ids": [c["config_id"]
                                                         for c in cfgs],
                  "fixed": gcfg["fixed"], "hashes": hashes,
                  "head_step": head_ck["step"], "flags": flags,
                  "device": str(DEV), "torch": torch.__version__,
                  "force_default": bool(args.force_default),
                  "truth_read_by_runner": False}
    with open(os.path.join(out_root, "run_record.json"), "w",
              encoding="utf-8") as f:
        json.dump(run_record, f, ensure_ascii=False, indent=1, default=str)

    print(f"[param] out={out_root} configs={len(cfgs)} datasets={ds_names} "
          f"device={DEV}", flush=True)

    status = []
    for name, (ds_cfg, entries) in datasets.items():
        for e in entries:
            pid = e["pair_id"]
            t_pair = time.perf_counter()

            def done(c):
                return os.path.isfile(os.path.join(
                    out_root, "parameters", "predictions", c, name, pid,
                    "predictions.npz"))

            todo = [c for c in cfgs if args.no_skip or not done(c["config_id"])]
            if not todo:
                print(f"[{name}/{pid}] all cached", flush=True)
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
                for spec in todo:
                    cidv = spec["config_id"]
                    cfg, kw = apply_config(base_cfg, params, spec)
                    t_cfg = time.perf_counter()

                    if cidv == "default" and not args.force_default:
                        t_rd = time.perf_counter()
                        payload = copy_default(name, pid, out_root, C3_CACHE)
                        if payload is not None:
                            payload["cache_read_s"] = np.array(
                                time.perf_counter() - t_rd)
                            write_payload(out_root, name, pid, payload, {
                                "config_id": cidv, "dataset": name,
                                "pair_id": pid, "reused": True,
                                "source": payload["reused_from"].item(),
                                "sha16": payload["reused_sha16"].item(),
                                "truth_read_by_runner": False})
                            print(f"[{name}/{pid}/{cidv}] cache reuse",
                                  flush=True)
                            continue

                    # ---- full inference of THIS configuration -----------
                    t_frz = time.perf_counter()
                    frozen = prepare_frozen_init(
                        model, o, fc, clat, cfg, theta_init=theta_init,
                        molecular_feedback=True, use_coarse=False,
                        beta_feedback=kw["beta_feedback"])
                    prep_wall = time.perf_counter() - t_frz
                    D_fit = float(frozen["ls"])
                    c_xy, c_hw = frozen["c_xy"], frozen["c_hw"]

                    g3 = solve_pair_geometry(
                        model, o, fc, head, cfg, coarse_lattice=clat,
                        frozen=frozen, init_transform=theta_init, robust=True,
                        lambda_anchor=float(gcfg["fixed"]
                                            ["lambda_anchor_upstream"]),
                        n_robust=int(gcfg["fixed"]["n_robust_upstream"]),
                        huber_scale=kw["huber_scale"],
                        ridge=float(gcfg["fixed"]["tail_ridge"]),
                        rigid_control=False, D_fit=D_fit,
                        use_b2=True, use_coarse=False, molecular_feedback=True,
                        pose_ref_native=False, robust_weights=True,
                        center_geometry=True,
                        beta_feedback=kw["beta_feedback"],
                        alpha_b2=kw["alpha_b2"])
                    up_wall = time.perf_counter() - t_frz - prep_wall

                    t1 = time.perf_counter()
                    th, tail_recs, tail_aux = robust_refit(
                        o.source_xy, g3["theta"], g3["pi"], None,
                        o.target_xy, o.target_halfwidth, c_xy, c_hw, cfg, D_fit,
                        theta_init=None,
                        lambda_anchor=float(gcfg["fixed"]
                                            ["lambda_anchor_tail"]),
                        n_iter=int(gcfg["fixed"]["n_iter_tail"]),
                        huber_scale=kw["huber_scale"],
                        ridge=float(gcfg["fixed"]["tail_ridge"]),
                        max_backtracks=int(gcfg["fixed"]["max_backtracks"]),
                        eta_init=float(gcfg["fixed"]["eta_init"]),
                        rigid=bool(gcfg["fixed"]["tail_rigid"]),
                        robust_weights=True, center_geometry=True)
                    tail_wall = time.perf_counter() - t1

                    src = o.source_xy.detach().cpu().numpy()
                    audit = dict(g3["audit"])
                    audit["tail"] = {"rigid_tail": True,
                                     "tail_steps": len(tail_recs),
                                     "tail_huber_min": float(min(
                                         r["huber_fine_min"] for r in tail_recs))}
                    audit["switches"] = {
                        "center_geometry": True,
                        "geometry_backend": "CenterGeometry",
                        "use_coarse": False,
                        "rigid_tail": True,
                        "use_b2": True,
                        "molecular_feedback": True,
                    }
                    audit["switch_audit"] = {
                        "center_geometry": True, "use_coarse": False,
                        "p3_rounds": int(cfg["rounds"]),
                        "warm_start_rounds": 3,
                        "beta_feedback": kw["beta_feedback"],
                        "alpha_b2": kw["alpha_b2"],
                        "lam_trust": float(cfg["lam_trust"]),
                        "huber_scale": kw["huber_scale"],
                        "lambda_anchor_upstream": float(
                            gcfg["fixed"]["lambda_anchor_upstream"]),
                        "lambda_anchor_tail": float(
                            gcfg["fixed"]["lambda_anchor_tail"]),
                    }
                    payload = dict(
                        dataset=np.array(name), pair_id=np.array(pid),
                        config_id=np.array(cidv),
                        param=np.array(spec["param"] or "none"),
                        value=np.array(1.0 if spec["value"] is None
                                       else spec["value"]),
                        pred_xy_warp=np.asarray(coords(th, o.source_xy),
                                                dtype=np.float64),
                        theta=th.detach().cpu().numpy().astype(np.float64),
                        pred_I0=np.asarray(coords(theta_init, o.source_xy),
                                           dtype=np.float64),
                        pi=g3["pi"].detach().cpu().numpy().astype(np.float32),
                        pred_xy_transport=g3["pred_xy_transport"].detach()
                        .cpu().numpy().astype(np.float64),
                        source_xy=src.astype(np.float64),
                        target_xy=o.target_xy.detach().cpu().numpy(),
                        target_halfwidth=o.target_halfwidth.detach().cpu()
                        .numpy(),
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
                        rounds_json=g3["rounds"],
                        tail_records_json=tail_recs,
                        audit_json=np.array(json.dumps(audit,
                                                       ensure_ascii=False,
                                                       default=str)),
                        repaired_json=np.array(json.dumps(
                            {"tail": {k: float(np.mean(v))
                                      for k, v in tail_aux.items()}},
                            ensure_ascii=False, default=str)),
                        reused=np.array(False),
                        cache_read_s=np.array(0.0),
                        config_json={k: v for k, v in cfg.items()},
                    )
                    write_payload(out_root, name, pid, payload, {
                        "config_id": cidv, "dataset": name, "pair_id": pid,
                        "param": spec["param"], "value": spec["value"],
                        "reused": False,
                        "ot_calls": int(g3["ot_calls"]),
                        "geometry_updates": int(g3["geometry_updates"]
                                                + len(tail_recs)),
                        "switch_audit": audit["switch_audit"],
                        "walltime_s": up_wall + tail_wall,
                        "truth_read_by_runner": False})
                    print(f"[{name}/{pid}/{cidv}] ot={g3['ot_calls']} "
                          f"geom={g3['geometry_updates']+len(tail_recs)} "
                          f"{time.perf_counter()-t_cfg:.2f}s", flush=True)
            finally:
                model.geometry = geom_orig

            status.append({"dataset": name, "pair_id": pid,
                           "n_configs": len(todo),
                           "wall_s": time.perf_counter() - t_pair})
            print(f"[{name}/{pid}] done {time.perf_counter()-t_pair:.1f}s",
                  flush=True)

    if status:
        with open(os.path.join(out_root, "run_status.csv"), "w", newline="",
                  encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(status[0]))
            w.writeheader()
            w.writerows(status)
    print("[param] finished", flush=True)


if __name__ == "__main__":
    main()
