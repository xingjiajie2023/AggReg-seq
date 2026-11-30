#!/usr/bin/env python
"""Run the five embryo2-frozen groups on the NEW 12 aggregation tasks.

Groups (all recomputed from the NEW observations; no dev-embryo cache is read):
  I0  PCA-MNN initialisation only (no plan)
  C0  A0 + P3 with the B2 correction forced to zero -> frozen plan -> 5-step
      rigid robust refit (lambda_anchor=0)
  R1  A0 + P3 + B2 (G0 path)                          -> frozen plan -> same refit
  R2  PCA-MNN init -> G3 upstream (B2 + robust affine + pose anchor 0.1) ->
      frozen plan -> same refit
  G3up  the G3 upstream result itself (audit only, NOT one of the five groups)

Spateo is run separately in baselines/env_spateo by run_spateo_embryo2.py.

Observation-only: `supervision.npz` is never opened here.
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
from aggreg.p3_inference import solve_pair
from aggreg.p5_inference import prepare_frozen, solve_pair_p5
from eval_p5 import load_config as load_p5_config, load_head, load_model
from run_p3 import build_observation
from run_ntre_geometry import (coords, load_raw_observables, npz_safe,
                               save_group, sha16)

DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
GROUPS = ("I0", "C0", "R1", "R2")


def rigid_post(src, theta, pi_f, pi_c, fine_xy, fine_hw, c_xy, c_hw,
               cfg, D_fit, rcfg, step_prefix="rigid"):
    """The same rigid refit as R1/R2/C0 in the dev run (5 IRLS, no backtrack)."""
    tr = Trajectory()
    from aggreg.ops import apply_affine
    tr.add("plan_start", apply_affine(src, theta), step_kind="frozen_plan_pose")
    theta_new, recs, aux = robust_refit(
        src, theta, pi_f, pi_c, fine_xy, fine_hw, c_xy, c_hw, cfg, D_fit,
        theta_init=None,
        lambda_anchor=float(rcfg["lambda_anchor"]),
        n_iter=int(rcfg["n_iter"]),
        huber_scale=float(rcfg["huber_scale"]),
        ridge=float(rcfg["ridge"]),
        max_backtracks=int(rcfg["max_backtracks"]),
        eta_init=float(rcfg["eta_init"]),
        rigid=bool(rcfg["rigid"]), traj=tr, step_prefix=step_prefix)
    return theta_new, recs, aux, tr


def run_pair(entry, i0, model, head, cfg, gcfg, out_root, hashes,
             skip_existing=True):
    pid = entry["pair_id"]
    need = [g for g in ("I0", "C0", "R1", "R2", "G3up") if not (
        skip_existing and os.path.isfile(os.path.join(
            out_root, "predictions", g, pid, "predictions.npz")))]
    if not need:
        return {"pair_id": pid, "skipped": True}

    o, cv, fc, meta, clat = build_observation(entry["dir"], gcfg["_ex"])
    ctx_frozen = prepare_frozen(model, o, fc, clat, cfg)
    src = o.source_xy
    n = o.source_counts.shape[0]
    m = o.target_counts.shape[0]
    D = float(meta["diag"])
    D_fit = float(ctx_frozen["ls"])
    c_xy, c_hw = ctx_frozen["c_xy"], ctx_frozen["c_hw"]
    theta_init = i0["theta_init"]
    rcfg = gcfg["robust"]
    base = lambda: dict(
        pair_id=pid, source_xy=src.detach().cpu().numpy().astype(np.float64),
        target_xy=o.target_xy.detach().cpu().numpy(),
        target_halfwidth=o.target_halfwidth.detach().cpu().numpy(),
        coord_diag=np.array([D]), mask=np.ones(n, dtype=bool),
        spot_ids=np.arange(m), source_ids=np.asarray(o.source_ids),
        coarse_parent=np.asarray(cv["parent"]),
        coarse_xy=np.asarray(cv["xy"]),
        coarse_halfwidth=np.asarray(cv["halfwidth"]),
        N=np.array([n]), M=np.array([m]), D_fit=np.array([D_fit]),
        config_json={k: v for k, v in gcfg.items() if not k.startswith("_")})
    results = {}

    # ------------------------------- I0 --------------------------------
    if "I0" in need:
        p = base() | dict(
            group="I0", pred_xy_warp=i0["pred_I0"],
            pred_xy_transport=np.full_like(i0["pred_I0"], np.nan),
            theta=theta_init, pi=np.array([[np.nan]]),
            pi_coarse=np.array([[np.nan]]), n_hat=np.array([np.nan]),
            ot_calls=np.array([0]), geometry_updates=np.array([0]),
            walltime_s=np.array([gcfg["_init_s"]]),
            end_to_end_s=np.array([gcfg["_init_s"]]),
            init_compute_s=np.array([gcfg["_init_s"]]),
            backtracks=np.array([0]), lambda_anchor=np.array([0.0]),
            init_anchors=i0["anchors"],
            init_json={"workflow": i0["workflow"], "pca_k": i0["pca_k"],
                       "num_mnn": i0["num_mnn"],
                       "note": "PCA-MNN init only; no plan"})
        tr = Trajectory()
        tr.add("I_orig", src.detach().cpu().numpy(), step_kind="original")
        tr.add("I0", i0["pred_I0"], step_kind="pca_mnn_init")
        p.update(tr.as_payload())
        save_group(out_root, "I0", pid, p,
                   {"group": "I0", "pair_id": pid, "hashes": hashes,
                    "n_anchors": i0["n_anchors"]})
        results["I0"] = p

    # ------------------- C0: P3 without B2 -> rigid ---------------------
    if "C0" in need:
        t0 = time.perf_counter()
        r = solve_pair(model, o, fc, cfg, coarse_lattice=clat)
        plan_wall = time.perf_counter() - t0
        tp = r["pred_xy_transport"].detach().cpu().numpy().astype(np.float64)
        pi_f = r["pi"].detach()
        pi_c = r["pi_coarse"].detach()
        t1 = time.perf_counter()
        th, recs, aux, tr = rigid_post(
            src, r["theta"].detach(), pi_f, pi_c, o.target_xy,
            o.target_halfwidth, c_xy, c_hw, cfg, D_fit, rcfg)
        refit_wall = time.perf_counter() - t1
        p = base() | dict(
            group="C0", pred_xy_warp=coords(th, src), pred_xy_transport=tp,
            theta=th.detach().cpu().numpy(),
            theta_start=r["theta"].detach().cpu().numpy(),
            pi=pi_f.cpu().numpy().astype(np.float32),
            pi_coarse=pi_c.cpu().numpy().astype(np.float32),
            n_hat=r["n_hat"].detach().cpu().numpy(),
            n_hat_coarse=r["n_hat_coarse"].detach().cpu().numpy(),
            ot_calls=np.array([0]),
            ot_calls_cumulative=np.array([r["ot_calls"]]),
            geometry_updates=np.array([len(recs)]),
            backtracks=np.array([sum(x["backtracks"] for x in recs)]),
            walltime_s=np.array([refit_wall]),
            plan_walltime_s=np.array([plan_wall]),
            end_to_end_s=np.array([plan_wall + refit_wall]),
            init_compute_s=np.array([0.0]),
            lambda_anchor=np.array([float(rcfg["lambda_anchor"])]),
            rigid_fit=np.array([True]),
            plan_source=np.array("P3_noB2_new_pair"),
            robust_records_json=recs,
            init_json={"init_transform_applied": False,
                       "b2_used": False,
                       "note": "A0+P3 only; B2 residual cost forced to 0"})
        for k, v in aux.items():
            p[f"weights_{k}"] = v
        p.update(tr.as_payload())
        save_group(out_root, "C0", pid, p,
                   {"group": "C0", "pair_id": pid, "hashes": hashes,
                    "b2_used": False, "plan_ot_calls": r["ot_calls"],
                    "refit_records": recs, "plan_wall_s": plan_wall})
        results["C0"] = p

    # --------------------- R1: G0 (P3+B2) -> rigid ----------------------
    if "R1" in need:
        t0 = time.perf_counter()
        g0 = solve_pair_p5(model, o, fc, head, cfg, coarse_lattice=clat,
                           frozen=ctx_frozen, diff_last_round=False)
        plan_wall = time.perf_counter() - t0
        tp = g0["pred_xy_transport"].detach().cpu().numpy().astype(np.float64)
        t1 = time.perf_counter()
        th, recs, aux, tr = rigid_post(
            src, g0["theta"].detach(), g0["pi"].detach(), g0["pi_coarse"].detach(),
            o.target_xy, o.target_halfwidth, c_xy, c_hw, cfg, D_fit, rcfg)
        refit_wall = time.perf_counter() - t1
        p = base() | dict(
            group="R1", pred_xy_warp=coords(th, src), pred_xy_transport=tp,
            theta=th.detach().cpu().numpy(),
            theta_start=g0["theta"].detach().cpu().numpy(),
            pi=g0["pi"].detach().cpu().numpy().astype(np.float32),
            pi_coarse=g0["pi_coarse"].detach().cpu().numpy().astype(np.float32),
            n_hat=g0["n_hat"].detach().cpu().numpy(),
            n_hat_coarse=g0["n_hat_coarse"].detach().cpu().numpy(),
            ot_calls=np.array([0]),
            ot_calls_cumulative=np.array([g0["ot_calls"]]),
            geometry_updates=np.array([len(recs)]),
            backtracks=np.array([sum(x["backtracks"] for x in recs)]),
            walltime_s=np.array([refit_wall]),
            plan_walltime_s=np.array([g0["walltime"]]),
            end_to_end_s=np.array([g0["walltime"] + refit_wall]),
            init_compute_s=np.array([0.0]),
            lambda_anchor=np.array([float(rcfg["lambda_anchor"])]),
            rigid_fit=np.array([True]),
            plan_source=np.array("G0_P3_B2_new_pair"),
            robust_records_json=recs, rounds_json=g0["rounds"],
            init_json={"init_transform_applied": False, "b2_used": True,
                       "note": "A0+P3+B2 (G0 path) then rigid refit"})
        for k, v in aux.items():
            p[f"weights_{k}"] = v
        p.update(tr.as_payload())
        save_group(out_root, "R1", pid, p,
                   {"group": "R1", "pair_id": pid, "hashes": hashes,
                    "b2_used": True, "plan_ot_calls": g0["ot_calls"],
                    "rounds": g0["rounds"], "refit_records": recs})
        results["R1"] = p

    # ------------- R2: MNN -> G3 upstream -> rigid post-process ---------
    if "R2" in need:
        lam3 = float(gcfg["g3_upstream"]["lambda_anchor"])
        t0 = time.perf_counter()
        frozen = prepare_frozen_init(model, o, fc, clat, cfg,
                                     theta_init=theta_init)
        tr3 = Trajectory()
        tr3.add("I_orig", src.detach().cpu().numpy(), step_kind="original")
        tr3.add("I0", coords(theta_init, src), step_kind="pca_mnn_init")
        g3 = solve_pair_geometry(
            model, o, fc, head, cfg, coarse_lattice=clat, frozen=frozen,
            init_transform=theta_init, robust=True,
            lambda_anchor=lam3,
            n_robust=int(gcfg["g3_upstream"]["n_robust"]),
            huber_scale=float(rcfg["huber_scale"]),
            ridge=float(rcfg["ridge"]), rigid_control=False, traj=tr3,
            D_fit=D_fit)
        g3_wall = time.perf_counter() - t0
        t1 = time.perf_counter()
        th, recs, aux, tr = rigid_post(
            src, g3["theta"].detach(), g3["pi"].detach(),
            g3["pi_coarse"].detach(), o.target_xy, o.target_halfwidth,
            c_xy, c_hw, cfg, D_fit, rcfg)
        refit_wall = time.perf_counter() - t1
        # G3 upstream saved for audit (not one of the five groups)
        if "G3up" in need:
            p3 = base() | dict(
                group="G3up", pred_xy_warp=g3["pred_xy_warp"].detach().cpu().numpy().astype(np.float64),
                pred_xy_transport=g3["pred_xy_transport"].detach().cpu().numpy().astype(np.float64),
                theta=g3["theta"].detach().cpu().numpy(),
                pi=g3["pi"].detach().cpu().numpy().astype(np.float32),
                pi_coarse=g3["pi_coarse"].detach().cpu().numpy().astype(np.float32),
                n_hat=g3["n_hat"].detach().cpu().numpy(),
                n_hat_coarse=g3["n_hat_coarse"].detach().cpu().numpy(),
                ot_calls=np.array([g3["ot_calls"]]), geometry_updates=np.array([g3["geometry_updates"]]),
                walltime_s=np.array([g3_wall]),
                end_to_end_s=np.array([g3_wall + gcfg["_init_s"]]),
                init_compute_s=np.array([gcfg["_init_s"]]),
                backtracks=np.array([sum(x["backtracks"] for x in g3["rounds"])]),
                lambda_anchor=np.array([lam3]), init_anchors=i0["anchors"],
                rounds_json=g3["rounds"], robust_records_json=g3["robust_records"],
                init_json={"init_transform_applied": True, "b2_used": True,
                           "lambda_anchor": lam3})
            for k, v in g3["aux_weights"].items():
                p3[f"weights_{k}"] = v
            p3.update(tr3.as_payload())
            save_group(out_root, "G3up", pid, p3,
                       {"group": "G3up", "pair_id": pid, "hashes": hashes,
                        "rounds": g3["rounds"], "ot_calls": g3["ot_calls"]})
        p = base() | dict(
            group="R2", pred_xy_warp=coords(th, src),
            pred_xy_transport=g3["pred_xy_transport"].detach().cpu().numpy().astype(np.float64),
            theta=th.detach().cpu().numpy(),
            theta_start=g3["theta"].detach().cpu().numpy(),
            pi=g3["pi"].detach().cpu().numpy().astype(np.float32),
            pi_coarse=g3["pi_coarse"].detach().cpu().numpy().astype(np.float32),
            n_hat=g3["n_hat"].detach().cpu().numpy(),
            n_hat_coarse=g3["n_hat_coarse"].detach().cpu().numpy(),
            ot_calls=np.array([0]),
            ot_calls_cumulative=np.array([g3["ot_calls"]]),
            geometry_updates=np.array([len(recs)]),
            backtracks=np.array([sum(x["backtracks"] for x in recs)]),
            walltime_s=np.array([refit_wall]),
            plan_walltime_s=np.array([g3_wall]),
            end_to_end_s=np.array([g3_wall + refit_wall + gcfg["_init_s"]]),
            init_compute_s=np.array([gcfg["_init_s"]]),
            lambda_anchor=np.array([float(rcfg["lambda_anchor"])]),
            rigid_fit=np.array([True]),
            plan_source=np.array("G3_new_pair"),
            init_anchors=i0["anchors"], robust_records_json=recs,
            rounds_json=g3["rounds"],
            init_json={"init_transform_applied": True, "b2_used": True,
                       "g3_lambda_anchor": lam3,
                       "rigid_lambda_anchor": float(rcfg["lambda_anchor"]),
                       "note": "MNN -> G3 upstream -> rigid post-process"})
        for k, v in aux.items():
            p[f"weights_{k}"] = v
        p.update(tr.as_payload())
        save_group(out_root, "R2", pid, p,
                   {"group": "R2", "pair_id": pid, "hashes": hashes,
                    "g3_rounds": g3["rounds"], "refit_records": recs,
                    "g3_wall_s": g3_wall, "refit_wall_s": refit_wall,
                    "g3_ot_calls": g3["ot_calls"]})
        results["R2"] = p

    return {"pair_id": pid, "skipped": False, "groups": sorted(results)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/embryo2_frozen.yaml")
    ap.add_argument("--out", default=None)
    ap.add_argument("--pairs", default="all")
    ap.add_argument("--manifest", default=None,
                    help="override manifest (used by the dev-set interface check)")
    ap.add_argument("--no-skip", action="store_true")
    args = ap.parse_args()

    gcfg = yaml.safe_load(open(args.config, encoding="utf-8"))
    out_root = args.out or gcfg["out_predictions"]
    os.makedirs(out_root, exist_ok=True)
    _, cfg = load_p5_config(gcfg["p5_config"])

    man = args.manifest or os.path.join(gcfg["out_inputs"], "manifest.jsonl")
    entries = [json.loads(l) for l in open(man, encoding="utf-8") if l.strip()]
    if args.pairs != "all":
        want = set(args.pairs.split(","))
        entries = [e for e in entries if e["pair_id"] in want]

    ex = load_extractor(gcfg["feature_pca"])
    gcfg["_ex"] = ex
    model, flags = load_model(gcfg["model_ckpt"])
    g_dim = load_raw_observables(entries[0]["dir"])["A_X"].shape[1]
    head, head_ck = load_head(gcfg["head_ckpt"], gcfg["head_mode"],
                              model.eps, g_dim, DEV)
    hashes = {"model_ckpt": sha16(gcfg["model_ckpt"]),
              "head_ckpt": sha16(gcfg["head_ckpt"]),
              "p5_config": sha16(gcfg["p5_config"]),
              "geometry_config": sha16(args.config),
              "manifest": sha16(man),
              "feature_pca": sha16(gcfg["feature_pca"])}
    rec = {"protocol": gcfg["protocol"], "groups": list(GROUPS),
           "pairs": [e["pair_id"] for e in entries], "seed": gcfg["seed"],
           "device": str(DEV), "flags": flags, "head_step": head_ck["step"],
           "p5_cfg": cfg, "g3_lambda_anchor": gcfg["g3_upstream"]["lambda_anchor"],
           "rigid": gcfg["robust"], "hashes": hashes,
           "truth_read_by_runner": False, "torch": torch.__version__}
    json.dump(rec, open(os.path.join(out_root, "run_record.json"), "w",
                        encoding="utf-8"), ensure_ascii=False, indent=1,
              default=str)

    print(f"[embryo2] out={out_root} pairs={len(entries)} device={DEV}",
          flush=True)
    for e in entries:
        t0 = time.perf_counter()
        raw = load_raw_observables(e["dir"])
        ti = time.perf_counter()
        i0 = pca_mnn_init(raw["A_xy"], raw["A_X"], raw["B_xy"], raw["B_Y"],
                          raw["genes"], seed=int(gcfg["init"]["seed"]),
                          pca_k=int(gcfg["init"]["pca_k"]),
                          num_mnn=int(gcfg["init"]["num_mnn"]),
                          stair_vendor=gcfg["stair_vendor"])
        gcfg["_init_s"] = time.perf_counter() - ti
        r = run_pair(e, i0, model, head, cfg, gcfg, out_root, hashes,
                     skip_existing=not args.no_skip)
        print(f"[{e['pair_id']}] {r.get('groups', 'skipped')} "
              f"anchors={i0['n_anchors']} ({time.perf_counter()-t0:.1f}s)",
              flush=True)
    print("EMBRYO2_RUNNER_DONE", flush=True)


if __name__ == "__main__":
    main()
