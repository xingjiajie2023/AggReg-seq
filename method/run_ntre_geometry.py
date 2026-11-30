#!/usr/bin/env python
"""Runner for the frozen A0+P3+B2 nTRE / G0-G3 inference experiments.

Observation-only. `supervision.npz` is NEVER opened here; scoring lives in
eval_ntre_geometry.py, which runs as a separate process.

  python -u run_ntre_geometry.py --out outputs/ntre_geometry \
      --groups I0,G0,G1,G2,G3,R1 --pairs all
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import time

import numpy as np
import scipy.sparse as sp
import torch
import yaml

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
torch.use_deterministic_algorithms(True)

from aggreg.data.feature_pca import load_extractor
from aggreg.geometry_refine import (Trajectory, pca_mnn_init,
                                    prepare_frozen_init, robust_refit,
                                    solve_pair_geometry)
from aggreg.ops import apply_affine
from aggreg.p5_inference import prepare_frozen, solve_pair_p5
from eval_p5 import load_config as load_p5_config, load_head, load_model
from run_p3 import build_observation

GROUPS = ("I0", "G0", "G1", "G2", "G3", "R1")
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def sha16(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()[:16]


def load_raw_observables(pair_dir):
    """Raw float64 coords / float32 counts, exactly as the STAIR baseline saw."""
    z = dict(np.load(os.path.join(pair_dir, "observation.npz")))
    A_xy = np.asarray(z["source_xy"], dtype=np.float64)
    B_xy = np.asarray(z["fine_xy"], dtype=np.float64)
    genes = np.asarray(z["gene_ids"])
    A_X = sp.load_npz(os.path.join(pair_dir, "source_counts.npz")).toarray().astype(np.float32)
    B_Y = sp.load_npz(os.path.join(pair_dir, "fine_counts.npz")).toarray().astype(np.float32)
    D = float(json.load(open(os.path.join(pair_dir, "meta.json")))["diag"])
    return dict(A_xy=A_xy, B_xy=B_xy, genes=genes, A_X=A_X, B_Y=B_Y, D=D)


def clone_traj(src):
    t = Trajectory()
    for s in src.steps:
        meta = {k: v for k, v in s.items()
                if k not in ("index", "kind", "coords")}
        t.add(s["kind"], s["coords"], **meta)
    return t


def npz_safe(d):
    """Convert a dict of arrays/lists/scalars into np.savez-compatible values."""
    out = {}
    for k, v in d.items():
        if v is None:
            out[k] = np.array("NA")
        elif isinstance(v, np.ndarray):
            out[k] = v
        elif isinstance(v, (str, dict, list)):
            out[k] = np.array(v if isinstance(v, str) else json.dumps(
                v, ensure_ascii=False, default=str))
        else:
            out[k] = np.array(v)
    return out


def save_group(out_root, group, pair_id, payload, record):
    pd = os.path.join(out_root, "predictions", group, pair_id)
    ld = os.path.join(out_root, "logs")
    os.makedirs(pd, exist_ok=True)
    os.makedirs(ld, exist_ok=True)
    np.savez_compressed(os.path.join(pd, "predictions.npz"), **npz_safe(payload))
    with open(os.path.join(ld, f"{group}__{pair_id}.json"), "w",
              encoding="utf-8") as f:
        json.dump(record, f, ensure_ascii=False, indent=1, default=str)


def coords(theta, source_xy):
    th = torch.as_tensor(theta, dtype=source_xy.dtype, device=source_xy.device)
    return apply_affine(source_xy, th).detach().cpu().numpy().astype(np.float64)


def build_context(entry, ex, cfg, model):
    o, cv, fc, meta, clat = build_observation(entry["dir"], ex)
    frozen0 = prepare_frozen(model, o, fc, clat, cfg)
    return dict(entry=entry, o=o, cv=cv, fc=fc, meta=meta, clat=clat,
                frozen=frozen0)


def run_pair(ctx, i0, model, head, cfg, gcfg, groups, out_root,
             lambda_anchor, hashes, skip_existing=True, init_s=0.0):
    e, o, clat, fc = ctx["entry"], ctx["o"], ctx["clat"], ctx["fc"]
    pid = e["pair_id"]
    src = o.source_xy
    n, m = o.source_counts.shape[0], o.target_counts.shape[0]
    D_fit = ctx["frozen"]["ls"]
    theta_init = i0["theta_init"]
    results = {}

    need = [g for g in groups if not (skip_existing and os.path.isfile(
        os.path.join(out_root, "predictions", g, pid, "predictions.npz")))]
    if not need:
        return {"pair_id": pid, "skipped": True}

    # ---------------- I0 (reference row, no plan) -------------------------
    if "I0" in need:
        payload = dict(
            group="I0", pair_id=pid, pred_xy_warp=i0["pred_I0"],
            pred_xy_transport=np.full_like(i0["pred_I0"], np.nan),
            source_xy=src.detach().cpu().numpy().astype(np.float64),
            theta=theta_init, pi=np.array([[np.nan]]),
            pi_coarse=np.array([[np.nan]]), n_hat=np.array([np.nan]),
            coord_diag=np.array([i0["D"]]),
            mask=np.ones(n, dtype=bool),
            spot_ids=np.arange(m), source_ids=np.asarray(o.source_ids),
            coarse_parent=np.asarray(ctx["cv"]["parent"]),
            coarse_xy=np.asarray(ctx["cv"]["xy"]),
            coarse_halfwidth=np.asarray(ctx["cv"]["halfwidth"]),
            ot_calls=np.array([0]), geometry_updates=np.array([0]),
            walltime_s=np.array([float(init_s)]),
            end_to_end_s=np.array([float(init_s)]),
            init_compute_s=np.array([float(init_s)]),
            backtracks=np.array([0]), lambda_anchor=np.array([0.0]),
            init_anchors=i0["anchors"],
            init_json=dict(i0_info={k: v for k, v in i0.items()
                                    if k not in ("pred_I0", "anchors")}),
            config_json=gcfg,
        )
        tr = Trajectory()
        tr.add("I_orig", src.detach().cpu().numpy(), step_kind="original")
        tr.add("I0", i0["pred_I0"], step_kind="pca_mnn_init")
        payload.update(tr.as_payload())
        rec = {"group": "I0", "pair_id": pid, "n_anchors": i0["n_anchors"],
               "hashes": hashes, "note": "initialisation reference only; no plan"}
        save_group(out_root, "I0", pid, payload, rec)
        results["I0"] = payload

    # ---------------- G0: unmodified P5 / B2 ------------------------------
    need_g0 = "G0" in need
    if need_g0:
        t0 = time.perf_counter()
        res = solve_pair_p5(model, o, fc, head, cfg, coarse_lattice=clat,
                            frozen=ctx["frozen"], diff_last_round=False)
        wall = float(res["walltime"])
        tr = Trajectory()
        tr.add("I_orig", src.detach().cpu().numpy(), step_kind="original")
        tr.add("G0_start", coords(ctx["frozen"]["theta0"], src),
               step_kind="native_warm_start")
        for r in res["rounds"]:
            tr.add(f"r{r['round']}_accepted", coords(r["theta"], src),
                   round=r["round"], accepted=r["accepted"], E=r["E"],
                   backtracks=r["backtracks"], theta=r["theta"])
        pil = res["pi"].detach().cpu().numpy().astype(np.float32)
        pic = res["pi_coarse"].detach().cpu().numpy().astype(np.float32)
        payload = dict(
            group="G0", pair_id=pid,
            pred_xy_warp=res["pred_xy_warp"].detach().cpu().numpy().astype(np.float64),
            pred_xy_transport=res["pred_xy_transport"].detach().cpu().numpy().astype(np.float64),
            theta=res["theta"].detach().cpu().numpy(),
            pi=pil, pi_coarse=pic,
            n_hat=res["n_hat"].detach().cpu().numpy(),
            n_hat_coarse=res["n_hat_coarse"].detach().cpu().numpy(),
            source_xy=src.detach().cpu().numpy().astype(np.float64),
            target_xy=o.target_xy.detach().cpu().numpy(),
            target_halfwidth=o.target_halfwidth.detach().cpu().numpy(),
            coord_diag=np.array([i0["D"]]), mask=np.ones(n, dtype=bool),
            spot_ids=np.arange(m), source_ids=np.asarray(o.source_ids),
            coarse_parent=np.asarray(ctx["cv"]["parent"]),
            coarse_xy=np.asarray(ctx["cv"]["xy"]),
            coarse_halfwidth=np.asarray(ctx["cv"]["halfwidth"]),
            ot_calls=np.array([res["ot_calls"]]),
            geometry_updates=np.array([len(res["rounds"])]),
            walltime_s=np.array([wall]), end_to_end_s=np.array([wall]),
            backtracks=np.array([sum(r["backtracks"] for r in res["rounds"])]),
            lambda_anchor=np.array([0.0]),
            init_json={"init_transform_applied": False,
                       "note": "original prepare_frozen + solve_pair_p5"},
            config_json=gcfg, rounds_json=res["rounds"],
        )
        payload.update(tr.as_payload())
        rec = {"group": "G0", "pair_id": pid, "hashes": hashes,
               "rounds": res["rounds"], "ot_calls": res["ot_calls"],
               "walltime_s": wall}
        save_group(out_root, "G0", pid, payload, rec)
        results["G0"] = payload
    else:
        p = np.load(os.path.join(out_root, "predictions", "G0", pid,
                                 "predictions.npz"), allow_pickle=False)
        results["G0"] = dict(p)

    g0 = results["G0"]
    g0_theta = torch.as_tensor(g0["theta"], dtype=src.dtype, device=src.device)
    g0_pi = torch.as_tensor(g0["pi"], dtype=src.dtype, device=src.device)
    g0_pic = torch.as_tensor(g0["pi_coarse"], dtype=src.dtype, device=src.device)
    g0_wall = float(np.asarray(g0["walltime_s"]).reshape(-1)[0])

    # ------------- G1 / R1: FIXED G0 plan, robust refit only --------------
    for group, rigid in (("G1", False), ("R1", True)):
        if group not in need:
            continue
        t0 = time.perf_counter()
        tr = clone_traj(_traj_from_payload(g0))
        theta_new, recs, aux = robust_refit(
            src, g0_theta, g0_pi, g0_pic,
            o.target_xy, o.target_halfwidth,
            ctx["frozen"]["c_xy"], ctx["frozen"]["c_hw"],
            cfg, D_fit, theta_init=None, lambda_anchor=0.0,
            n_iter=int(gcfg["robust"]["n_iter"]),
            huber_scale=float(gcfg["robust"]["huber_scale"]),
            ridge=float(gcfg["robust"]["ridge"]),
            max_backtracks=int(gcfg["robust"]["max_backtracks"]),
            rigid=rigid, traj=tr, step_prefix="robust")
        wall = time.perf_counter() - t0
        payload = dict(
            group=group, pair_id=pid,
            pred_xy_warp=coords(theta_new, src),
            pred_xy_transport=np.asarray(g0["pred_xy_transport"]),
            theta=theta_new.detach().cpu().numpy(),
            pi=np.asarray(g0["pi"]), pi_coarse=np.asarray(g0["pi_coarse"]),
            n_hat=np.asarray(g0["n_hat"]),
            n_hat_coarse=np.asarray(g0["n_hat_coarse"]),
            source_xy=np.asarray(g0["source_xy"]),
            target_xy=o.target_xy.detach().cpu().numpy(),
            target_halfwidth=o.target_halfwidth.detach().cpu().numpy(),
            coord_diag=np.asarray(g0["coord_diag"]),
            mask=np.asarray(g0["mask"]), spot_ids=np.asarray(g0["spot_ids"]),
            source_ids=np.asarray(g0["source_ids"]),
            coarse_parent=np.asarray(ctx["cv"]["parent"]),
            coarse_xy=np.asarray(ctx["cv"]["xy"]),
            coarse_halfwidth=np.asarray(ctx["cv"]["halfwidth"]),
            ot_calls=np.array([0]), geometry_updates=np.array([len(recs)]),
            ot_calls_cumulative=np.array([res_ot(g0)]),
            walltime_s=np.array([wall]),
            end_to_end_s=np.array([wall + g0_wall]),
            backtracks=np.array([sum(r["backtracks"] for r in recs)]),
            lambda_anchor=np.array([0.0]),
            rigid_fit=np.array([bool(rigid)]),
            init_json={"init_transform_applied": False,
                       "plan": "FROZEN verbatim from G0 (no OT, no B2 call)",
                       "rigid_control": bool(rigid)},
            config_json=gcfg, robust_records_json=recs,
            weights_huber_fine=aux["huber_fine"],
            weights_huber_coarse=aux["huber_coarse"],
            weights_conf_fine=aux["conf_fine"],
            weights_conf_coarse=aux["conf_coarse"],
        )
        payload.update(tr.as_payload())
        plan_same = bool(np.array_equal(np.asarray(g0["pi"]),
                                        np.asarray(payload["pi"])))
        plan_c_same = bool(np.array_equal(np.asarray(g0["pi_coarse"]),
                                          np.asarray(payload["pi_coarse"])))
        rec = {"group": group, "pair_id": pid, "hashes": hashes,
               "plan_identical_to_G0": plan_same,
               "plan_coarse_identical_to_G0": plan_c_same,
               "new_ot_calls": 0, "new_b2_calls": 0,
               "robust_records": recs, "rigid_control": bool(rigid),
               "walltime_s": wall, "D_fit": D_fit}
        save_group(out_root, group, pid, payload, rec)
        results[group] = payload

    # ---------------- G2 / G3: MNN init + own loop ------------------------
    for group, robust, lam in (("G2", False, 0.0),
                               ("G3", True, float(lambda_anchor))):
        if group not in need:
            continue
        t0 = time.perf_counter()
        frozen = prepare_frozen_init(model, o, fc, clat, cfg,
                                     theta_init=theta_init)
        tr = Trajectory()
        tr.add("I_orig", src.detach().cpu().numpy(), step_kind="original")
        tr.add("I0", coords(theta_init, src), step_kind="pca_mnn_init")
        tr.add("warm_start", coords(frozen["theta0"], src),
               step_kind="loop_start",
               note="loop starts at I0; pi0/P0 come from THIS group's native_loop(init_transform=I0)")
        tr.add("native_loop_theta", coords(frozen["native_theta"], src),
               step_kind="diagnostic",
               note="native warm-start loop's OWN fitted theta (NOT used as loop start)")
        res = solve_pair_geometry(
            model, o, fc, head, cfg, coarse_lattice=clat, frozen=frozen,
            init_transform=theta_init, robust=robust,
            lambda_anchor=lam,
            n_robust=int(gcfg["robust"]["n_iter"]),
            huber_scale=float(gcfg["robust"]["huber_scale"]),
            ridge=float(gcfg["robust"]["ridge"]),
            rigid_control=False, traj=tr, D_fit=D_fit)
        wall = time.perf_counter() - t0
        payload = dict(
            group=group, pair_id=pid,
            pred_xy_warp=res["pred_xy_warp"].detach().cpu().numpy().astype(np.float64),
            pred_xy_transport=res["pred_xy_transport"].detach().cpu().numpy().astype(np.float64),
            theta=res["theta"].detach().cpu().numpy(),
            pi=res["pi"].detach().cpu().numpy().astype(np.float32),
            pi_coarse=res["pi_coarse"].detach().cpu().numpy().astype(np.float32),
            n_hat=res["n_hat"].detach().cpu().numpy(),
            n_hat_coarse=res["n_hat_coarse"].detach().cpu().numpy(),
            source_xy=src.detach().cpu().numpy().astype(np.float64),
            target_xy=o.target_xy.detach().cpu().numpy(),
            target_halfwidth=o.target_halfwidth.detach().cpu().numpy(),
            coord_diag=np.array([i0["D"]]), mask=np.ones(n, dtype=bool),
            spot_ids=np.arange(m), source_ids=np.asarray(o.source_ids),
            coarse_parent=np.asarray(ctx["cv"]["parent"]),
            coarse_xy=np.asarray(ctx["cv"]["xy"]),
            coarse_halfwidth=np.asarray(ctx["cv"]["halfwidth"]),
            ot_calls=np.array([res["ot_calls"]]),
            geometry_updates=np.array([res["geometry_updates"]]),
            walltime_s=np.array([wall]),
            end_to_end_s=np.array([wall + float(init_s)]),
            init_compute_s=np.array([float(init_s)]),
            backtracks=np.array([sum(r["backtracks"] for r in res["rounds"])]),
            lambda_anchor=np.array([lam]),
            init_anchors=i0["anchors"],
            init_json={
                "init_transform_applied": True,
                "theta_init": theta_init.tolist(),
                "n_anchors": i0["n_anchors"],
                "pca_k": i0["pca_k"], "num_mnn": i0["num_mnn"],
                "expression": i0["expression"], "workflow": i0["workflow"],
                "native_loop_theta": frozen["native_theta"].detach().cpu().numpy().tolist(),
                "loop_start_theta": frozen["theta0"].detach().cpu().numpy().tolist(),
                "P0_from_own_native_loop": True,
                "init_transform_double_applied": False,
                "rigid_fit_residual": i0["rigid_fit_residual"],
            },
            config_json=gcfg, rounds_json=res["rounds"],
            robust_records_json=res["robust_records"],
        )
        for k, v in res["aux_weights"].items():
            payload[f"weights_{k}"] = v
        payload.update(tr.as_payload())
        rec = {"group": group, "pair_id": pid, "hashes": hashes,
               "rounds": res["rounds"], "ot_calls": res["ot_calls"],
               "geometry_updates": res["geometry_updates"],
               "robust_records": res["robust_records"],
               "lambda_anchor": lam, "walltime_s": wall, "D_fit": D_fit,
               "native_loop_theta": frozen["native_theta"].detach().cpu().numpy().tolist()}
        save_group(out_root, group, pid, payload, rec)
        results[group] = payload

    return {"pair_id": pid, "skipped": False, "groups": sorted(set(need)),
            "D_fit": D_fit}


def res_ot(payload):
    return int(np.asarray(payload["ot_calls"]).reshape(-1)[0])


def _traj_from_payload(p):
    """Rebuild a Trajectory from a saved predictions.npz payload."""
    t = Trajectory()
    steps = json.loads(str(np.asarray(p["steps_json"]).item()))
    for s in steps:
        key = f"traj_{s['index']:03d}"
        c = np.asarray(p[key]) if key in p else None
        if c is None:
            continue
        meta = {k: v for k, v in s.items()
                if k not in ("index", "kind", "coords")}
        t.add(s["kind"], c, **meta)
    return t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/ntre_geometry.yaml")
    ap.add_argument("--out", default=None)
    ap.add_argument("--groups", default=",".join(GROUPS))
    ap.add_argument("--pairs", default="all")
    ap.add_argument("--lambda-anchor", type=float, default=None)
    ap.add_argument("--no-skip", action="store_true")
    args = ap.parse_args()

    gcfg = yaml.safe_load(open(args.config, encoding="utf-8"))
    out_root = args.out or gcfg["out"]
    os.makedirs(out_root, exist_ok=True)
    conf5, cfg = load_p5_config(gcfg["p5_config"])
    groups = [g.strip() for g in args.groups.split(",") if g.strip()]
    unknown = [g for g in groups if g not in GROUPS]
    if unknown:
        raise SystemExit(f"unknown groups {unknown}; valid {GROUPS}")
    lam = (float(gcfg["lambda_anchor"]) if args.lambda_anchor is None
           else float(args.lambda_anchor))

    entries = [json.loads(l) for l in open(gcfg["manifest"], encoding="utf-8")
               if l.strip()]
    if args.pairs != "all":
        want = set(args.pairs.split(","))
        entries = [e for e in entries if e["pair_id"] in want]
    ex = load_extractor(gcfg["feature_pca"])

    model, flags = load_model(gcfg["model_ckpt"])
    g_dim = load_raw_observables(entries[0]["dir"])["A_X"].shape[1]
    head, head_ck = load_head(gcfg["head_ckpt"], gcfg["head_mode"],
                              model.eps, g_dim, DEV)
    hashes = {
        "model_ckpt": sha16(gcfg["model_ckpt"]),
        "head_ckpt": sha16(gcfg["head_ckpt"]),
        "p5_config": sha16(gcfg["p5_config"]),
        "geometry_config": sha16(args.config),
        "manifest": sha16(gcfg["manifest"]),
        "feature_pca": sha16(gcfg["feature_pca"]),
    }
    run_record = {
        "protocol": gcfg["protocol"], "created": gcfg["created"],
        "groups": groups, "pairs": [e["pair_id"] for e in entries],
        "seed": gcfg["seed"], "lambda_anchor_G3": lam,
        "device": str(DEV), "flags": flags,
        "head_step": head_ck["step"],
        "head_best_metric": head_ck.get("best_metric"),
        "p5_cfg_hash": __import__("eval_p5").sha16_obj(cfg),
        "p5_cfg": cfg, "geometry_cfg": gcfg, "hashes": hashes,
        "truth_read_by_runner": False,
        "python": __import__("sys").version.split()[0],
        "torch": torch.__version__,
    }
    with open(os.path.join(out_root, "run_record.json"), "w",
              encoding="utf-8") as f:
        json.dump(run_record, f, ensure_ascii=False, indent=1, default=str)

    print(f"[runner] out={out_root} groups={groups} pairs={len(entries)} "
          f"lambda_anchor={lam} device={DEV}", flush=True)
    for e in entries:
        t0 = time.perf_counter()
        ctx = build_context(e, ex, cfg, model)
        raw = load_raw_observables(e["dir"])
        t_init = time.perf_counter()
        i0 = pca_mnn_init(raw["A_xy"], raw["A_X"], raw["B_xy"], raw["B_Y"],
                          raw["genes"], seed=int(gcfg["init"]["seed"]),
                          pca_k=int(gcfg["init"]["pca_k"]),
                          num_mnn=int(gcfg["init"]["num_mnn"]),
                          stair_vendor=gcfg["stair_vendor"])
        init_s = time.perf_counter() - t_init
        i0["D"] = raw["D"]
        r = run_pair(ctx, i0, model, head, cfg, gcfg, groups, out_root,
                     lam, hashes, skip_existing=not args.no_skip,
                     init_s=init_s)
        print(f"[{e['pair_id']}] {r.get('groups', 'skipped')} "
              f"n_anchors={i0['n_anchors']} "
              f"({time.perf_counter()-t0:.1f}s)", flush=True)
    print("RUNNER_DONE", flush=True)


if __name__ == "__main__":
    main()
