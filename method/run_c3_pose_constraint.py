#!/usr/bin/env python
"""C3 plan frozen; three geometry outputs compared (no OT, no retraining).

Groups (one plan, one upstream state, only the FINAL geometry solve differs):

  A_I0_init        pred = T_I0(source)                 (no refit)
  B_C3_rigid_free  5-step rigid WLS from the C3 upstream pose, lambda = 0
  C_C3_rigid_init1 same start / same 5 iterations, pose anchored to T_I0,
                   lambda_init = 1.0

Objective actually minimised by B and C (identical except the last term):

  E(T) = mean_k w_k rho_delta(d_k) / D^2 + lambda_init * mean_i ||T(x_i) - T_I0(x_i)||^2 / D^2

with d_k the distance to the centre-point projection target (C3 geometry) and
w_k the Huber x confidence weights, exactly as in the frozen C3 tail.  At
lambda_init = 1.0 the pose term carries the same total weight as the whole
data term, i.e. a genuine 1:1 trade-off, not a soft nudge.

`pi`, `pi_coarse` and `pred_xy_transport` are COPIED BITWISE from the C3
payload, so correspondence and transport are identical by construction; only
`pred_xy_warp` / `theta` can change.
"""
from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np
import torch
import scipy.sparse as sp
import yaml

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
torch.use_deterministic_algorithms(True)

from aggreg.geometry_refine import Trajectory, pca_mnn_init, robust_refit
from aggreg.ops import apply_affine
from run_ntre_geometry import coords, npz_safe, sha16

GROUPS = ["A_I0_init", "B_C3_rigid_free", "C_C3_rigid_init1"]
ALIAS = {"A": GROUPS[0], "B": GROUPS[1], "C": GROUPS[2],
         "I0": GROUPS[0], "FREE": GROUPS[1], "ANCHOR": GROUPS[2]}
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")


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


def raw_observables(pair_dir):
    z = dict(np.load(os.path.join(pair_dir, "observation.npz")))
    A_xy = np.asarray(z["source_xy"], dtype=np.float64)
    B_xy = np.asarray(z["fine_xy"], dtype=np.float64)
    genes = np.asarray(z["gene_ids"])
    A_X = sp.load_npz(os.path.join(pair_dir, "source_counts.npz")
                      ).toarray().astype(np.float32)
    B_Y = sp.load_npz(os.path.join(pair_dir, "fine_counts.npz")
                      ).toarray().astype(np.float32)
    D = float(json.load(open(os.path.join(pair_dir, "meta.json"),
                             encoding="utf-8"))["diag"])
    return dict(A_xy=A_xy, B_xy=B_xy, genes=genes, A_X=A_X, B_Y=B_Y, D=D)


def write_payload(out_root, group, ds, pid, payload, record):
    pd = os.path.join(out_root, "predictions", group, ds, pid)
    ld = os.path.join(out_root, "logs")
    os.makedirs(pd, exist_ok=True)
    os.makedirs(ld, exist_ok=True)
    np.savez_compressed(os.path.join(pd, "predictions.npz"), **npz_safe(payload))
    with open(os.path.join(ld, f"{group}__{ds}__{pid}.json"), "w",
              encoding="utf-8") as f:
        json.dump(record, f, ensure_ascii=False, indent=1, default=str)


def run_pair(ds, pid, e, gcfg, out_root):
    src_dir = os.path.join(gcfg["c3_source"], ds, pid, "predictions.npz")
    c3 = load_npz(src_dir)

    pi = np.asarray(c3["pi"], dtype=np.float32)
    pi_coarse = np.asarray(c3["pi_coarse"], dtype=np.float32)
    transport = np.asarray(c3["pred_xy_transport"], dtype=np.float64)
    src_np = np.asarray(c3["source_xy"], dtype=np.float64)
    theta_start = np.asarray(c3["theta_start"], dtype=np.float64)
    theta_c3 = np.asarray(c3["theta"], dtype=np.float64)
    pred_c3 = np.asarray(c3["pred_xy_warp"], dtype=np.float64)
    tx = torch.as_tensor(np.asarray(c3["target_xy"]), dtype=torch.float32,
                         device=DEV)
    thw = torch.as_tensor(np.asarray(c3["target_halfwidth"]),
                          dtype=torch.float32, device=DEV)
    c_xy = torch.as_tensor(np.asarray(c3["coarse_xy"]), dtype=torch.float32,
                           device=DEV)
    c_hw = torch.as_tensor(np.asarray(c3["coarse_halfwidth"]),
                           dtype=torch.float32, device=DEV)
    D_fit = float(np.asarray(c3["D_fit"]).reshape(-1)[0])
    ot_calls = int(np.asarray(c3["ot_calls"]).reshape(-1)[0])
    n = src_np.shape[0]
    src = torch.as_tensor(src_np, dtype=torch.float32, device=DEV)
    pi_t = torch.as_tensor(pi, dtype=torch.float32, device=DEV)

    # ---- rebuild I0 exactly as the C3 run did -----------------------------
    t0 = time.perf_counter()
    raw = raw_observables(e["dir"])
    i0 = pca_mnn_init(raw["A_xy"], raw["A_X"], raw["B_xy"], raw["B_Y"],
                      raw["genes"], seed=int(gcfg["init"]["seed"]),
                      pca_k=int(gcfg["init"]["pca_k"]),
                      num_mnn=int(gcfg["init"]["num_mnn"]),
                      stair_vendor=gcfg["stair_vendor"])
    init_s = time.perf_counter() - t0
    theta_i0 = np.asarray(i0["theta_init"], dtype=np.float64)
    pred_i0 = np.asarray(i0["pred_I0"], dtype=np.float64)
    aff_i0 = (np.hstack([np.ones((n, 1)), src_np]) @ theta_i0)

    rcfg = gcfg["robust"]
    cfg = {"w_fine": float(gcfg["multiview"]["w_fine"]),
           "w_coarse": float(gcfg["multiview"]["w_coarse"])}
    lam_init = float(gcfg["lambda_init"])
    ti0 = torch.as_tensor(theta_i0, dtype=torch.float32, device=DEV)
    tstart = torch.as_tensor(theta_start, dtype=torch.float32, device=DEV)

    def _np(x):
        return (x.detach().cpu().numpy() if torch.is_tensor(x)
                else np.asarray(x, dtype=np.float64))

    # shared pre-tail context for the trajectory plots
    def base_payload(theta, pred, group, extra):
        # carry ONLY frozen upstream/plan fields; never inherit C3's traj_*
        p = {k: v for k, v in c3.items()
             if not k.startswith("traj_") and k != "steps_json"}
        p.pop("robust_records_json", None)
        p.update(
            arm=np.array(group), group=np.array(group), dataset=np.array(ds),
            pair_id=np.array(pid),
            pred_xy_warp=np.asarray(_np(pred), dtype=np.float64),
            theta=np.asarray(_np(theta), dtype=np.float64),
            theta_start=theta_start, theta_I0=theta_i0,
            pi=pi, pi_coarse=pi_coarse, pred_xy_transport=transport,
            ot_calls=np.array([ot_calls]),
            ot_calls_tail=np.array([0]),
            lambda_init=np.array([extra.pop("lambda_init", 0.0)]),
            init_compute_s=np.array([init_s]),
            config_json={k: v for k, v in gcfg.items() if not k.startswith("_")},
        )
        p.update(extra)
        return p

    # ---- A: I0 coordinates -------------------------------------------------
    trA = Trajectory()
    trA.add("I_orig", src_np, step_kind="original")
    trA.add("I0", pred_i0, step_kind="pca_mnn_init")
    auditA = {"switches": {"center_geometry": True, "rigid_tail": False},
              "geometry": "theta_I0 applied to source coordinates",
              "pose_reference": "pca_mnn_init_pose", "lambda_init": 0.0,
              "n_anchors": int(i0["n_anchors"]),
              "i0_rigid_fit_residual": float(i0["rigid_fit_residual"]),
              "affine_equals_pred_max": float(np.abs(aff_i0 - pred_i0).max()),
              "ot_calls": ot_calls, "shared": "plan copied from C3"}
    pA = base_payload(theta_i0, aff_i0, GROUPS[0], dict(
        geometry_updates=np.array([0]), backtracks=np.array([0]),
        walltime_s=np.array([init_s]), tail_wall_s=np.array([0.0]),
        end_to_end_s=np.array([init_s]), incremental_wall_s=np.array([0.0]),
        upstream_wall_s=np.array([0.0]), robust_records_json=[],
        reused=np.array(False), audit_json=auditA,
        shared_prefix_note=np.array("plan copied bitwise from C3; no refit")))
    pA.update(trA.as_payload())
    write_payload(out_root, GROUPS[0], ds, pid, pA,
                  {"group": GROUPS[0], "dataset": ds, "pair_id": pid,
                   "reused": False, "ot_calls": ot_calls,
                   "geometry_updates": 0, "walltime_s": init_s,
                   "end_to_end_s": init_s, "incremental_wall_s": 0.0,
                   "truth_read_by_runner": False})

    # ---- B: current C3 geometry, recomputed and checked bitwise ------------
    t1 = time.perf_counter()
    thB, recB, auxB = robust_refit(
        src, tstart, pi_t, None, tx, thw, c_xy, c_hw, cfg, D_fit,
        theta_init=None, lambda_anchor=0.0, n_iter=int(rcfg["n_iter"]),
        huber_scale=float(rcfg["huber_scale"]), ridge=float(rcfg["ridge"]),
        max_backtracks=int(rcfg["max_backtracks"]),
        eta_init=float(rcfg["eta_init"]), rigid=bool(rcfg["rigid"]),
        traj=None, step_prefix="rigid", robust_weights=True,
        center_geometry=bool(rcfg["center_geometry"]))
    wallB = time.perf_counter() - t1
    predB = coords(thB, src)
    d_theta = float(np.abs(thB.detach().cpu().numpy() - theta_c3).max())
    d_pred = float(np.abs(predB - pred_c3).max())

    auditB = jsonish(c3["audit_json"])
    auditB["switches"]["rigid_tail"] = True
    auditB["tail"] = {"rigid_tail": True, "tail_steps": len(recB),
                      "tail_views": "fine"}
    auditB["pose_reference"] = "none (lambda_init = 0)"
    auditB["lambda_init"] = 0.0
    auditB["reproduction"] = {"theta_maxdiff_vs_c3": d_theta,
                              "warp_maxdiff_vs_c3": d_pred,
                              "bitwise": bool(d_pred == 0.0),
                              "mode": "recomputed, not copied"}
    trB = Trajectory()
    trB.add("I_orig", src_np, step_kind="original")
    trB.add("I0", pred_i0, step_kind="pca_mnn_init")
    trB.add("upstream", coords(tstart, src), step_kind="c3_upstream_pose")
    for r in recB:
        trB.add(f"rigid_{r['iter']}",
                apply_affine(src, torch.as_tensor(r["theta"],
                                                 dtype=torch.float32,
                                                 device=DEV)),
                geometry_update=r["iter"], E=r["E"], E_region=r["E_region"],
                E_pose=r["E_pose"], accepted=r["accepted"],
                theta=r["theta"])
    pB = base_payload(thB, predB, GROUPS[1], dict(
        geometry_updates=np.array([len(recB)]),
        backtracks=np.array([sum(r["backtracks"] for r in recB)]),
        walltime_s=np.array([wallB]), tail_wall_s=np.array([wallB]),
        end_to_end_s=np.array([init_s + wallB]),
        incremental_wall_s=np.array([wallB]),
        upstream_wall_s=np.array([0.0]),
        robust_records_json=recB, audit_json=auditB, reused=np.array(False),
        shared_prefix_note=np.array("C3 plan/upstream reused; tail recomputed "
                                    "and verified bitwise")))
    for k, v in auxB.items():
        pB[f"tail_weights_{k}"] = v
    pB.update(trB.as_payload())
    write_payload(out_root, GROUPS[1], ds, pid, pB,
                  {"group": GROUPS[1], "dataset": ds, "pair_id": pid,
                   "reused": False, "ot_calls": ot_calls,
                   "geometry_updates": len(recB), "walltime_s": wallB,
                   "end_to_end_s": init_s + wallB, "incremental_wall_s": wallB,
                   "bitwise_vs_c3": bool(d_pred == 0.0),
                   "truth_read_by_runner": False})

    # ---- C: same start / same iterations, pose anchored to I0 --------------
    t2 = time.perf_counter()
    thC, recC, auxC = robust_refit(
        src, tstart, pi_t, None, tx, thw, c_xy, c_hw, cfg, D_fit,
        theta_init=ti0, lambda_anchor=lam_init,
        n_iter=int(rcfg["n_iter"]),
        huber_scale=float(rcfg["huber_scale"]), ridge=float(rcfg["ridge"]),
        max_backtracks=int(rcfg["max_backtracks"]),
        eta_init=float(rcfg["eta_init"]), rigid=bool(rcfg["rigid"]),
        traj=None, step_prefix="rigid", robust_weights=True,
        center_geometry=bool(rcfg["center_geometry"]))
    wallC = time.perf_counter() - t2
    predC = coords(thC, src)

    auditC = json.loads(json.dumps(auditB))
    auditC.pop("reproduction", None)
    auditC["switches"]["lambda_init"] = lam_init
    auditC["pose_reference"] = "pca_mnn_init_pose (theta_I0)"
    auditC["lambda_init"] = lam_init
    auditC["anchor"] = {
        "theta_I0": theta_i0.tolist(),
        "pose_term_final": recC[-1]["E_pose"],
        "pose_term_first": recC[0]["E_pose"],
        "theta_vs_I0_max": float(np.abs(
            thC.detach().cpu().numpy() - theta_i0).max()),
        "displacement_to_I0_nTRE_units": float(
            np.sqrt(recC[-1]["E_pose"] / max(lam_init, 1e-12)))}
    trC = Trajectory()
    trC.add("I_orig", src_np, step_kind="original")
    trC.add("I0", pred_i0, step_kind="pca_mnn_init")
    trC.add("upstream", coords(tstart, src), step_kind="c3_upstream_pose")
    for r in recC:
        trC.add(f"rigid_{r['iter']}",
                apply_affine(src, torch.as_tensor(r["theta"],
                                                 dtype=torch.float32,
                                                 device=DEV)),
                geometry_update=r["iter"], E=r["E"], E_region=r["E_region"],
                E_pose=r["E_pose"], accepted=r["accepted"],
                theta=r["theta"])
    pC = base_payload(thC, predC, GROUPS[2], dict(
        geometry_updates=np.array([len(recC)]),
        backtracks=np.array([sum(r["backtracks"] for r in recC)]),
        walltime_s=np.array([wallC]), tail_wall_s=np.array([wallC]),
        end_to_end_s=np.array([init_s + wallC]),
        incremental_wall_s=np.array([wallC]),
        upstream_wall_s=np.array([0.0]), lambda_init=np.array([lam_init]),
        robust_records_json=recC, audit_json=auditC, reused=np.array(False),
        shared_prefix_note=np.array("C3 plan/upstream reused; only the pose "
                                    "anchor added to the final solve")))
    for k, v in auxC.items():
        pC[f"tail_weights_{k}"] = v
    pC.update(trC.as_payload())
    write_payload(out_root, GROUPS[2], ds, pid, pC,
                  {"group": GROUPS[2], "dataset": ds, "pair_id": pid,
                   "reused": False, "ot_calls": ot_calls,
                   "geometry_updates": len(recC), "walltime_s": wallC,
                   "end_to_end_s": init_s + wallC, "incremental_wall_s": wallC,
                   "lambda_init": lam_init, "truth_read_by_runner": False})

    return {"dataset": ds, "pair_id": pid, "ot_calls": ot_calls,
            "b_vs_c3_theta_maxdiff": d_theta,
            "b_vs_c3_warp_maxdiff": d_pred,
            "b_bitwise_ok": bool(d_pred == 0.0),
            "pi_sha16": __import__("hashlib").sha256(
                np.ascontiguousarray(pi).tobytes()).hexdigest()[:16],
            "E_pose_start": recC[0]["E_pose"],
            "E_pose_end": recC[-1]["E_pose"],
            "E_region_start": recC[0]["E_region"],
            "E_region_end": recC[-1]["E_region"],
            "tail_wall_B": wallB, "tail_wall_C": wallC, "init_s": init_s}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/c3_pose_constraint.yaml")
    ap.add_argument("--out", default=None)
    ap.add_argument("--datasets", default="dev,embryo2")
    ap.add_argument("--pairs", default="all")
    ap.add_argument("--no-skip", action="store_true")
    args = ap.parse_args()

    gcfg = yaml.safe_load(open(args.config, encoding="utf-8"))
    out_root = args.out or gcfg["out"]
    os.makedirs(out_root, exist_ok=True)

    want_ds = [d.strip() for d in args.datasets.split(",") if d.strip()]
    filters = (None if args.pairs == "all"
               else {p.strip() for p in args.pairs.split(",") if p.strip()})

    recs = []
    for ds_name in want_ds:
        entries = [json.loads(l) for l in
                   open(gcfg["datasets"][ds_name]["manifest"],
                        encoding="utf-8") if l.strip()]
        for e in entries:
            pid = e["pair_id"]
            if filters and pid not in filters:
                continue
            done = all(os.path.isfile(os.path.join(
                out_root, "predictions", g, ds_name, pid, "predictions.npz"))
                for g in GROUPS)
            if done and not args.no_skip:
                print(f"[{ds_name}/{pid}] cached", flush=True)
                continue
            t0 = time.perf_counter()
            r = run_pair(ds_name, pid, e, gcfg, out_root)
            recs.append(r)
            print(f"[{ds_name}/{pid}] A/B/C done in "
                  f"{time.perf_counter()-t0:.2f}s | B==C3 {r['b_bitwise_ok']} "
                  f"(dwarp {r['b_vs_c3_warp_maxdiff']:.1e}) | "
                  f"E_pose {r['E_pose_start']:.3e}->{r['E_pose_end']:.3e}",
                  flush=True)

    rp = os.path.join(out_root, "run_record.json")
    hist = []
    if os.path.isfile(rp) and not args.no_skip:
        hist = json.load(open(rp, encoding="utf-8")).get("runs", [])
    hist.append({"when": time.strftime("%Y-%m-%d %H:%M:%S"),
                 "pairs": len(recs), "records": recs})
    json.dump({"config": gcfg, "runs": hist},
              open(rp, "w", encoding="utf-8"), ensure_ascii=False, indent=1,
              default=str)
    print(f"wrote {rp} ({len(recs)} pairs this call)")


if __name__ == "__main__":
    main()
