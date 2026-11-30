#!/usr/bin/env python
"""Centre-point geometry x multi-view x final rigid tail: 2x2 combination.

centre_geometry is FIXED ON in all four groups (the upstream geometry backend
is replaced end to end: matching cost, B2 edge state, shared fit and the final
rigid objective).  The two remaining switches are crossed:

    C1_center_multi_tail     multi-view ON , rigid tail ON   (= prior arm, cache)
    C2_center_multi_no_tail  multi-view ON , rigid tail OFF  (C1 upstream pose)
    C3_center_fine_tail      multi-view OFF, rigid tail ON
    C4_center_fine_no_tail   multi-view OFF, rigid tail OFF  (C3 upstream pose)

Compute sharing (section 4 of the brief):
  * C1 is the existing centre-geometry payload.  It is copied after verifying
    that the source config's frozen assets hash-equal this config's.
  * C2 is EXPORTED from C1's saved `theta_start` (the upstream accepted shared
    affine pose) -- no second OT solve; `pi` / `pi_coarse` / `pred_xy_transport`
    are copied bitwise, so plan and transport cannot drift.
  * C3/C4 share ONE fine-only upstream solve per pair: that solve emits C4
    (upstream pose) and is then copied for the 5-step rigid tail that emits C3.

Truth (`supervision.npz`) is NEVER opened here; scoring is
eval_center_combo_ablation.py, a separate process.

  python -u run_center_combo_ablation.py --datasets dev,embryo2 --groups all
  python -u run_center_combo_ablation.py --datasets dev --groups C1,C2 \\
      --force-multi --out outputs/center_combo_ablation_v1/_iface --no-skip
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

GROUPS = ["C1_center_multi_tail", "C2_center_multi_no_tail",
          "C3_center_fine_tail", "C4_center_fine_no_tail"]
ALIAS = {"C1": "C1_center_multi_tail", "C2": "C2_center_multi_no_tail",
         "C3": "C3_center_fine_tail", "C4": "C4_center_fine_no_tail"}


def load_npz(path):
    if not os.path.isfile(path):
        raise FileNotFoundError(path)
    return dict(np.load(path, allow_pickle=False))


def jsonish(v):
    if isinstance(v, np.ndarray):
        v = v.item() if v.ndim == 0 else v.tolist()
    if isinstance(v, str):
        try:
            return json.loads(v)
        except Exception:
            return v
    return v


def write_payload(out_root, group, ds, pid, payload, record):
    pd = os.path.join(out_root, "predictions", group, ds, pid)
    ld = os.path.join(out_root, "logs")
    os.makedirs(pd, exist_ok=True)
    os.makedirs(ld, exist_ok=True)
    np.savez_compressed(os.path.join(pd, "predictions.npz"), **npz_safe(payload))
    with open(os.path.join(ld, f"{group}__{ds}__{pid}.json"), "w",
              encoding="utf-8") as f:
        json.dump(record, f, ensure_ascii=False, indent=1, default=str)


def verify_reuse(cfg, ds_cfg):
    """The reused C1 payload must come from the SAME frozen assets."""
    src_path = ds_cfg["source_config"]
    src = yaml.safe_load(open(src_path, encoding="utf-8"))
    checks = {}
    for key in ("model_ckpt", "head_ckpt", "p5_config", "feature_pca"):
        a = sha16(cfg[key])
        b = sha16(src[key]) if src.get(key) else None
        checks[key] = {"this": a, "source": b, "equal": a == b}
    if src.get("head_mode") not in (None, cfg["head_mode"]):
        raise SystemExit(f"C1 reuse: head_mode mismatch {src.get('head_mode')}")
    bad = [k for k, v in checks.items() if not v["equal"]]
    if bad:
        raise SystemExit(f"C1 reuse forbidden, frozen assets differ: {bad}")
    return {"source_config": src_path,
            "source_config_sha16": sha16(src_path), "checks": checks}


# --------------------------------------------------------------------------
# C1 (cache) and C2 (exported from C1's upstream pose)
# --------------------------------------------------------------------------
def emit_c1_copy(ds, pid, src_dir, out_root, prov):
    src = os.path.join(src_dir, pid, "predictions.npz")
    if not os.path.isfile(src):
        raise SystemExit(f"missing C1 payload {src}")
    z = load_npz(src)
    audit = jsonish(z.get("audit_json", "{}"))
    sw = audit.get("switches", {})
    if sw.get("center_geometry") is not True:
        raise SystemExit(f"{src}: cached arm is not the centre-geometry arm")
    if sw.get("use_coarse") is not True or ((audit.get("tail") or {})
                                            .get("rigid_tail") is not True):
        raise SystemExit(f"{src}: cached arm is not multi-view + rigid tail")
    payload = {k: v for k, v in z.items()}
    payload.update(
        arm=np.array("C1"), group=np.array("C1_center_multi_tail"),
        dataset=np.array(ds), pair_id=np.array(pid), reused=np.array(True),
        reused_from=np.array(os.path.abspath(src)),
        reused_sha16=np.array(sha16(src)),
        reuse_note=np.array("centre+multi-view+tail, produced by the locked "
                            "ablation config; copied after asset check"),
        source_config_sha16=np.array(prov["source_config_sha16"]))
    rec = {"group": "C1_center_multi_tail", "dataset": ds, "pair_id": pid,
           "reused": True, "reused_from": os.path.abspath(src),
           "reused_sha16": sha16(src), "checks": prov["checks"],
           "audit": audit, "truth_read_by_runner": False}
    write_payload(out_root, "C1_center_multi_tail", ds, pid, payload, rec)
    return rec


def emit_no_tail(ds, pid, src, out_root, group_name, arm, note):
    """Export the upstream accepted pose of a cached/just-computed payload."""
    z = load_npz(src)
    src_xy = torch.as_tensor(z["source_xy"].astype(np.float32), device=DEV)
    th_start = torch.as_tensor(z["theta_start"].astype(np.float32), device=DEV)
    pred = apply_affine(src_xy, th_start).detach().cpu().numpy().astype(np.float64)

    up_wall = float(np.asarray(z["upstream_wall_s"]).reshape(-1)[0])
    init_s = float(np.asarray(z["init_compute_s"]).reshape(-1)[0])
    geom_up = float(np.asarray(z["geometry_updates"]).reshape(-1)[0])
    audit = jsonish(z.get("audit_json", "{}"))
    n_tail = int((audit.get("tail") or {}).get("tail_steps") or 0)

    steps = jsonish(z.get("steps_json", "[]"))
    kept_idx, kept = [], []
    for s in steps:
        if str(s.get("kind", "")).startswith("rigid"):
            continue
        kept_idx.append(int(s["index"]))
        kept.append(dict(s))
    payload = {k: v for k, v in z.items()
               if not (k.startswith("traj_") or k.startswith("tail_weights_"))}
    for j, s in enumerate(kept):
        payload[f"traj_{j:03d}"] = z[f"traj_{kept_idx[j]:03d}"]
        s["index"] = j
    payload["steps_json"] = np.array(json.dumps(kept, ensure_ascii=False,
                                                default=str))

    audit2 = json.loads(json.dumps(audit))
    audit2.setdefault("tail", {})
    audit2["tail"].update({"rigid_tail": False, "tail_steps": 0,
                           "tail_huber_min": None, "tail_conf_min": None,
                           "note": "tail skipped: upstream accepted pose is "
                                   "the final output"})
    audit2.setdefault("switches", {})["rigid_tail"] = False
    payload.update(
        arm=np.array(arm), group=np.array(group_name),
        dataset=np.array(ds), pair_id=np.array(pid),
        pred_xy_warp=pred, theta=z["theta_start"].astype(np.float64),
        geometry_updates=np.array([geom_up - n_tail]),
        walltime_s=np.array([up_wall]), tail_wall_s=np.array([0.0]),
        end_to_end_s=np.array([init_s + up_wall]), ot_calls_tail=np.array([0]),
        robust_records_json=[], audit_json=audit2, reused=np.array(True),
        derived=np.array("upstream_accepted_pose"),
        incremental_wall_s=np.array([0.0]),
        reused_from=np.array(os.path.abspath(src)),
        reused_sha16=np.array(sha16(src)), reuse_note=np.array(note))
    rec = {"group": group_name, "dataset": ds, "pair_id": pid, "reused": True,
           "derived_from": os.path.abspath(src),
           "derived_from_sha16": sha16(src), "audit": audit2,
           "derived": "upstream_accepted_pose (theta_start of the tail run)",
           "truth_read_by_runner": False}
    write_payload(out_root, group_name, ds, pid, payload, rec)
    return rec


# --------------------------------------------------------------------------
# C3/C4 (and, for the interface check, a fresh C1/C2)
# --------------------------------------------------------------------------
def emit_family(ds, pid, model, head, cfg, gcfg, o, fc, clat, i0, out_root, D,
                use_coarse, tail_group, notail_group, tail_arm, notail_arm):
    """ONE upstream solve with the given coarse switch -> tail and no-tail."""
    rcfg = gcfg["robust"]
    theta_init = np.asarray(i0["theta_init"]) if i0 else None
    lam3 = float(gcfg["g3_upstream"]["lambda_anchor"])
    init_s = float(gcfg.get("_init_s", 0.0))

    geom_orig = model.geometry
    model.geometry = CenterGeometry(ridge=getattr(geom_orig, "ridge", 1e-5))
    src = o.source_xy
    n = o.source_counts.shape[0]
    m = o.target_counts.shape[0]

    try:
        t_frz = time.perf_counter()
        frozen = prepare_frozen_init(
            model, o, fc, clat, cfg, theta_init=theta_init,
            molecular_feedback=True, use_coarse=use_coarse)
        prep_wall = time.perf_counter() - t_frz
        D_fit = float(frozen["ls"])
        c_xy, c_hw = frozen["c_xy"], frozen["c_hw"]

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
            use_b2=True, use_coarse=use_coarse, molecular_feedback=True,
            pose_ref_native=False, robust_weights=True, center_geometry=True)
        up_wall = time.perf_counter() - t0
        geom_up = int(g3["geometry_updates"])
        geom_name = type(model.geometry).__name__

        up_theta = g3["theta"].detach().cpu().numpy().astype(np.float64)
        up_pred = g3["pred_xy_warp"].detach().cpu().numpy().astype(np.float64)
        pi = g3["pi"].detach().cpu().numpy().astype(np.float32)
        pi_c_t = g3["pi_coarse"]
        pi_coarse = (pi_c_t.detach().cpu().numpy().astype(np.float32)
                     if pi_c_t is not None
                     else np.full((1, 1), np.nan, dtype=np.float32))
        transport = g3["pred_xy_transport"].detach().cpu().numpy().astype(np.float64)

        audit_base = {
            "switches": {"use_b2": True, "use_coarse": bool(use_coarse),
                         "molecular_feedback": True, "use_mnn": True,
                         "lambda_anchor_upstream": lam3,
                         "robust_weights": True, "center_geometry": True,
                         "geometry_backend": geom_name},
            "solver": g3["audit"],
            "init_transform_applied": theta_init is not None,
            "pose_reference": g3["audit"]["pose_reference"],
            "n_b2_weight": float(g3["n_hat"].detach().sum().item()),
            "n_anchors": int(i0["n_anchors"]) if i0 else 0,
            "shared_prefix": "one upstream solve shared by the tail and "
                             "no-tail groups of this family",
        }

        base = dict(
            dataset=ds, pair_id=pid,
            pred_xy_transport=transport, theta_start=up_theta,
            pi=pi, pi_coarse=pi_coarse,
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
            init_compute_s=np.array([init_s]),
            prep_wall_s=np.array([prep_wall]),
            upstream_wall_s=np.array([up_wall]),
            lambda_anchor_upstream=np.array([lam3]),
            lambda_anchor_tail=np.array([float(rcfg["lambda_anchor"])]),
            rounds_json=g3["rounds"],
            upstream_robust_records_json=g3["robust_records"],
            config_json={k: v for k, v in gcfg.items() if not k.startswith("_")})

        # ---- no-tail group: upstream accepted pose ----------------------
        audit4 = json.loads(json.dumps(audit_base))
        audit4["tail"] = {"rigid_tail": False, "tail_steps": 0,
                          "tail_huber_min": None, "tail_conf_min": None}
        p4 = dict(base)
        p4.update(
            arm=np.array(notail_arm), group=np.array(notail_group),
            pred_xy_warp=up_pred, theta=up_theta,
            geometry_updates=np.array([geom_up]),
            backtracks=np.array([sum(r["backtracks"] for r in g3["rounds"])]),
            walltime_s=np.array([up_wall]), tail_wall_s=np.array([0.0]),
            end_to_end_s=np.array([init_s + up_wall]),
            ot_calls_tail=np.array([0]),
            robust_records_json=[], audit_json=audit4,
            reused=np.array(False), incremental_wall_s=np.array([0.0]),
            shared_prefix_note=np.array("full upstream solve of this family"))
        for k, v in g3["aux_weights"].items():
            p4[f"upstream_weights_{k}"] = v
        p4.update(tr.as_payload())
        r4 = {"group": notail_group, "dataset": ds, "pair_id": pid,
              "reused": False, "audit": audit4, "ot_calls": g3["ot_calls"],
              "geometry_updates": geom_up, "walltime_s": up_wall,
              "end_to_end_s": init_s + up_wall, "incremental_wall_s": 0.0,
              "truth_read_by_runner": False}
        write_payload(out_root, notail_group, ds, pid, p4, r4)

        # ---- tail group: same upstream state + the frozen 5-step tail ---
        tr3 = Trajectory()
        for s in tr.steps:
            meta = {k: v for k, v in s.items()
                    if k not in ("index", "coords", "kind")}
            tr3.add(s["kind"], s["coords"], **meta)
        t1 = time.perf_counter()
        th, tail_recs, tail_aux = robust_refit(
            src, g3["theta"], g3["pi"], pi_c_t,
            o.target_xy, o.target_halfwidth, c_xy, c_hw, cfg, D_fit,
            theta_init=None,
            lambda_anchor=float(rcfg["lambda_anchor"]),
            n_iter=int(rcfg["n_iter"]),
            huber_scale=float(rcfg["huber_scale"]),
            ridge=float(rcfg["ridge"]),
            max_backtracks=int(rcfg["max_backtracks"]),
            eta_init=float(rcfg["eta_init"]), rigid=bool(rcfg["rigid"]),
            traj=tr3, step_prefix="rigid", robust_weights=True,
            center_geometry=True)
        tail_wall = time.perf_counter() - t1
        by_geom = bool(np.isfinite(pi_coarse).all() and pi_coarse.shape[0] == n)
        audit3 = json.loads(json.dumps(audit_base))
        audit3["tail"] = {"rigid_tail": True, "tail_steps": len(tail_recs),
                          "tail_huber_min": float(min(r["huber_fine_min"]
                                                      for r in tail_recs)),
                          "tail_conf_min": float(tail_recs[-1]["conf_fine_mean"]),
                          "tail_views": ("fine+coarse" if by_geom else "fine")}
        audit3["switches"]["rigid_tail"] = True
        p3 = dict(base)
        p3.update(
            arm=np.array(tail_arm), group=np.array(tail_group),
            pred_xy_warp=coords(th, src), theta=th.detach().cpu().numpy()
            .astype(np.float64),
            geometry_updates=np.array([geom_up + len(tail_recs)]),
            backtracks=np.array([sum(r["backtracks"] for r in g3["rounds"])
                                 + sum(r["backtracks"] for r in tail_recs)]),
            walltime_s=np.array([up_wall + tail_wall]),
            tail_wall_s=np.array([tail_wall]),
            end_to_end_s=np.array([init_s + up_wall + tail_wall]),
            ot_calls_tail=np.array([0]),
            robust_records_json=tail_recs, audit_json=audit3,
            reused=np.array(False), incremental_wall_s=np.array([tail_wall]),
            shared_prefix_note=np.array("reuses this family's upstream state; "
                                        "only the tail is incremental"))
        for k, v in g3["aux_weights"].items():
            p3[f"upstream_weights_{k}"] = v
        for k, v in tail_aux.items():
            p3[f"tail_weights_{k}"] = v
        p3.update(tr3.as_payload())
        r3 = {"group": tail_group, "dataset": ds, "pair_id": pid,
              "reused": False, "audit": audit3, "ot_calls": g3["ot_calls"],
              "geometry_updates": geom_up + len(tail_recs),
              "walltime_s": up_wall + tail_wall,
              "end_to_end_s": init_s + up_wall + tail_wall,
              "incremental_wall_s": tail_wall, "truth_read_by_runner": False}
        write_payload(out_root, tail_group, ds, pid, p3, r3)
        return r4, r3
    finally:
        model.geometry = geom_orig


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/center_combo_ablation.yaml")
    ap.add_argument("--out", default=None)
    ap.add_argument("--datasets", default="dev,embryo2")
    ap.add_argument("--groups", default="all")
    ap.add_argument("--pairs", default="all")
    ap.add_argument("--no-skip", action="store_true")
    ap.add_argument("--force-multi", action="store_true",
                    help="recompute C1/C2 with one fresh multi-view upstream "
                         "solve instead of copying/deriving (interface check)")
    args = ap.parse_args()

    gcfg = yaml.safe_load(open(args.config, encoding="utf-8"))
    out_root = args.out or gcfg["out"]
    os.makedirs(out_root, exist_ok=True)

    if args.groups == "all":
        groups = list(GROUPS)
    else:
        groups = [ALIAS.get(g.strip(), g.strip())
                  for g in args.groups.split(",") if g.strip()]
    unknown = [g for g in groups if g not in GROUPS]
    if unknown:
        raise SystemExit(f"unknown groups {unknown}")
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
              "combo_config": sha16(args.config)}
    run_record = {"protocol": gcfg["protocol"], "created": gcfg["created"],
                  "groups": groups,
                  "group_switches": {g: gcfg["groups"][g] for g in groups},
                  "datasets": {k: {"manifest": v[0]["manifest"],
                                   "n_pairs": len(v[1]),
                                   "pairs": [e["pair_id"] for e in v[1]]}
                               for k, v in datasets.items()},
                  "seed": gcfg["seed"], "device": str(DEV), "flags": flags,
                  "head_step": head_ck["step"], "hashes": hashes,
                  "p5_cfg": cfg,
                  "g3_lambda_anchor": gcfg["g3_upstream"]["lambda_anchor"],
                  "rigid_tail": gcfg["robust"], "multiview": gcfg["multiview"],
                  "force_multi": bool(args.force_multi),
                  "truth_read_by_runner": False, "torch": torch.__version__}
    with open(os.path.join(out_root, "run_record.json"), "w",
              encoding="utf-8") as f:
        json.dump(run_record, f, ensure_ascii=False, indent=1, default=str)

    print(f"[combo] out={out_root} groups={len(groups)} "
          f"datasets={ds_names} device={DEV}", flush=True)

    for name, (ds_cfg, entries) in datasets.items():
        for e in entries:
            pid = e["pair_id"]

            def done(g):
                return os.path.isfile(os.path.join(
                    out_root, "predictions", g, name, pid, "predictions.npz"))

            t0 = time.perf_counter()
            need_multi = {"C1_center_multi_tail",
                          "C2_center_multi_no_tail"} & set(groups)
            if need_multi:
                if args.force_multi:
                    raw = load_raw_observables(e["dir"])
                    ti = time.perf_counter()
                    i0 = pca_mnn_init(raw["A_xy"], raw["A_X"], raw["B_xy"],
                                      raw["B_Y"], raw["genes"],
                                      seed=int(gcfg["init"]["seed"]),
                                      pca_k=int(gcfg["init"]["pca_k"]),
                                      num_mnn=int(gcfg["init"]["num_mnn"]),
                                      stair_vendor=gcfg["stair_vendor"])
                    gcfg["_init_s"] = time.perf_counter() - ti
                    o, cv, fc, meta, clat = build_observation(e["dir"], ex)
                    D = float(json.load(open(os.path.join(e["dir"], "meta.json")))
                              ["diag"])
                    emit_family(name, pid, model, head, cfg, gcfg, o, fc, clat,
                                i0, out_root, D, use_coarse=True,
                                tail_group="C1_center_multi_tail",
                                notail_group="C2_center_multi_no_tail",
                                tail_arm="C1", notail_arm="C2")
                    print(f"[{name}/C1+C2/{pid}] computed "
                          f"({time.perf_counter()-t0:.2f}s)", flush=True)
                else:
                    prov = verify_reuse(gcfg, ds_cfg)
                    if not done("C1_center_multi_tail"):
                        emit_c1_copy(name, pid, ds_cfg["c1_reuse"], out_root,
                                     prov)
                    if not done("C2_center_multi_no_tail"):
                        emit_no_tail(name, pid,
                                     os.path.join(out_root, "predictions",
                                                  "C1_center_multi_tail", name,
                                                  pid, "predictions.npz"),
                                     out_root, "C2_center_multi_no_tail", "C2",
                                     "exported from C1 theta_start; pi/"
                                     "pi_coarse/transport copied bitwise; no "
                                     "second OT")
                    print(f"[{name}/C1+C2/{pid}] reuse/export "
                          f"({time.perf_counter()-t0:.2f}s)", flush=True)

            need_fine = {"C3_center_fine_tail",
                         "C4_center_fine_no_tail"} & set(groups)
            if need_fine:
                todo = [g for g in ("C3_center_fine_tail",
                                    "C4_center_fine_no_tail")
                        if g in groups and not done(g)]
                if not todo:
                    print(f"[{name}/C3+C4/{pid}] cached", flush=True)
                    continue
                raw = load_raw_observables(e["dir"])
                ti = time.perf_counter()
                i0 = pca_mnn_init(raw["A_xy"], raw["A_X"], raw["B_xy"],
                                  raw["B_Y"], raw["genes"],
                                  seed=int(gcfg["init"]["seed"]),
                                  pca_k=int(gcfg["init"]["pca_k"]),
                                  num_mnn=int(gcfg["init"]["num_mnn"]),
                                  stair_vendor=gcfg["stair_vendor"])
                gcfg["_init_s"] = time.perf_counter() - ti
                o, cv, fc, meta, clat = build_observation(e["dir"], ex)
                D = float(json.load(open(os.path.join(e["dir"], "meta.json")))
                          ["diag"])
                emit_family(name, pid, model, head, cfg, gcfg, o, fc, clat, i0,
                            out_root, D, use_coarse=False,
                            tail_group="C3_center_fine_tail",
                            notail_group="C4_center_fine_no_tail",
                            tail_arm="C3", notail_arm="C4")
                print(f"[{name}/C3+C4/{pid}] done "
                      f"({time.perf_counter()-t0:.2f}s)", flush=True)
    print("CENTER_COMBO_RUNNER_DONE", flush=True)


if __name__ == "__main__":
    main()
