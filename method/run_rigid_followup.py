#!/usr/bin/env python
"""R2 / C0 rigid follow-up runner (inference-time ONLY, no training).

R2: the G3 fine/coarse plan is FROZEN verbatim and only the transform is
    refit with the SAME rigid robust fitter used by R1 (5 IRLS steps,
    lambda_anchor=0). No OT, no B2 call.
C0: the A0-seed0 P3 `shared_transform_multiview` plan (NO B2 residual head,
    read from the existing cache) is frozen verbatim and refit with the same
    rigid fitter. C0 therefore isolates "what does B2 add after the rigid fit".

Geometry arrays (source coords, spot rectangles, coarse lattice) are read from
the G3 payload of the SAME pair, i.e. the same observation tensors that every
group in this project uses; they are cross-checked against observation.npz.
Only theta / plan / transport are taken from each group's own plan source.

Observation-only: `supervision.npz` is NEVER opened here. Scoring lives in
eval_rigid_followup.py, a separate process.

  python -u run_rigid_followup.py --out outputs/rigid_followup --groups R2,C0 --pairs all
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import time

import numpy as np
import torch
import yaml

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
torch.use_deterministic_algorithms(True)

from aggreg.geometry_refine import Trajectory, robust_refit
from aggreg.ops import apply_affine
from eval_p5 import load_config as load_p5_config

GROUPS = ("R2", "C0")
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def sha16(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()[:16]


def npz_safe(d):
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


def load_npz(path):
    if not os.path.isfile(path):
        raise FileNotFoundError(path)
    return dict(np.load(path, allow_pickle=False))


def g3_path(gcfg, pid):
    return os.path.join(gcfg["geometry_root"], "predictions", "G3", pid,
                        "predictions.npz")


def plan_path(gcfg, group, pid):
    if group == "R2":
        return g3_path(gcfg, pid)
    return os.path.join(gcfg["p3_cache_root"], pid, "predictions.npz")


def plan_source(group, pid, gcfg):
    """(payload, label, end-to-end cost already spent, cumulative OT calls)."""
    z = load_npz(plan_path(gcfg, group, pid))
    if group == "R2":
        return (z, "G3_frozen_plan",
                float(np.asarray(z["end_to_end_s"]).reshape(-1)[0]),
                int(np.asarray(z["ot_calls"]).reshape(-1)[0]))
    return (z, "P3_a0_seed0_noB2_frozen_plan",
            float(np.asarray(z["walltime"]).reshape(-1)[0]),
            int(np.asarray(z["ot_calls"]).reshape(-1)[0]))


def geometry_arrays(gcfg, pid):
    """Observation-derived arrays shared by every group (from the G3 payload)."""
    z = load_npz(g3_path(gcfg, pid))
    return dict(
        source_xy=np.asarray(z["source_xy"], dtype=np.float32),
        target_xy=np.asarray(z["target_xy"], dtype=np.float32),
        target_halfwidth=np.asarray(z["target_halfwidth"], dtype=np.float32),
        coarse_xy=np.asarray(z["coarse_xy"], dtype=np.float32),
        coarse_halfwidth=np.asarray(z["coarse_halfwidth"], dtype=np.float32),
        coarse_parent=np.asarray(z["coarse_parent"]),
        coord_diag=np.asarray(z["coord_diag"]),
        source_ids=np.asarray(z["source_ids"]),
        _raw=z,
    )


def run_pair(entry, gcfg, robust_cfg, groups, out_root, hashes, skip=True):
    pid = entry["pair_id"]
    need = [g for g in groups if not (skip and os.path.isfile(os.path.join(
        out_root, "predictions", g, pid, "predictions.npz")))]
    if not need:
        return {"pair_id": pid, "skipped": True}

    geom = geometry_arrays(gcfg, pid)

    # cross-check against the raw observation (never truth)
    obs = dict(np.load(os.path.join(entry["dir"], "observation.npz")))
    chk_src = float(np.abs(np.asarray(obs["source_xy"], dtype=np.float32)
                           - geom["source_xy"]).max())
    chk_fine = float(np.abs(np.asarray(obs["fine_xy"], dtype=np.float32)
                            - geom["target_xy"]).max())
    if chk_src != 0.0 or chk_fine != 0.0:
        raise SystemExit(f"{pid}: geometry arrays differ from observation.npz "
                         f"(src {chk_src}, fine {chk_fine})")
    del obs

    src_t = torch.tensor(geom["source_xy"], dtype=torch.float32, device=DEV)
    fine_xy = torch.tensor(geom["target_xy"], dtype=torch.float32, device=DEV)
    fine_hw = torch.tensor(geom["target_halfwidth"], dtype=torch.float32, device=DEV)
    c_xy = torch.tensor(geom["coarse_xy"], dtype=torch.float32, device=DEV)
    c_hw = torch.tensor(geom["coarse_halfwidth"], dtype=torch.float32, device=DEV)
    span = src_t.max(dim=0).values - src_t.min(dim=0).values
    D_fit = float(span.norm().detach())          # == p5_inference ls

    results = {}
    for g in need:
        src, label, plan_e2e, ot_cum = plan_source(g, pid, gcfg)
        theta_start = torch.tensor(np.asarray(src["theta"], dtype=np.float32),
                                   dtype=torch.float32, device=DEV)
        pi_f = torch.tensor(np.asarray(src["pi"], dtype=np.float32),
                            dtype=torch.float32, device=DEV)
        pi_c = torch.tensor(np.asarray(src["pi_coarse"], dtype=np.float32),
                            dtype=torch.float32, device=DEV)

        tr = Trajectory()
        tr.add("plan_start", apply_affine(src_t, theta_start),
               step_kind=f"frozen_{label}_pose")
        t0 = time.perf_counter()
        theta_new, recs, aux = robust_refit(
            src_t, theta_start, pi_f, pi_c, fine_xy, fine_hw, c_xy, c_hw,
            robust_cfg["_cfg"], D_fit, theta_init=None,
            lambda_anchor=float(robust_cfg["lambda_anchor"]),
            n_iter=int(robust_cfg["n_iter"]),
            huber_scale=float(robust_cfg["huber_scale"]),
            ridge=float(robust_cfg["ridge"]),
            max_backtracks=int(robust_cfg["max_backtracks"]),
            eta_init=float(robust_cfg["eta_init"]),
            rigid=bool(robust_cfg["rigid"]), traj=tr, step_prefix="rigid")
        wall = time.perf_counter() - t0

        pred = apply_affine(src_t, theta_new).detach().cpu().numpy().astype(np.float64)
        payload = dict(
            group=g, pair_id=pid, pred_xy_warp=pred,
            pred_xy_transport=np.asarray(src["pred_xy_transport"], dtype=np.float64),
            theta=theta_new.detach().cpu().numpy(),
            theta_start=np.asarray(src["theta"]),
            pi=np.asarray(src["pi"]), pi_coarse=np.asarray(src["pi_coarse"]),
            n_hat=np.asarray(src["n_hat"]),
            n_hat_coarse=np.asarray(src.get("n_hat_coarse",
                                             np.zeros(1, dtype=np.float32))),
            source_xy=geom["source_xy"].astype(np.float64),
            target_xy=geom["target_xy"], target_halfwidth=geom["target_halfwidth"],
            coord_diag=geom["coord_diag"],
            mask=np.ones(len(geom["source_xy"]), dtype=bool),
            spot_ids=np.arange(np.asarray(src["pi"]).shape[1]),
            source_ids=geom["source_ids"],
            coarse_parent=geom["coarse_parent"],
            coarse_xy=geom["coarse_xy"], coarse_halfwidth=geom["coarse_halfwidth"],
            ot_calls=np.array([0]),
            ot_calls_cumulative=np.array([ot_cum]),
            geometry_updates=np.array([len(recs)]),
            backtracks=np.array([sum(r["backtracks"] for r in recs)]),
            walltime_s=np.array([wall]),
            end_to_end_s=np.array([wall + plan_e2e]),
            init_compute_s=np.array([0.0]),
            lambda_anchor=np.array([float(robust_cfg["lambda_anchor"])]),
            rigid_fit=np.array([True]),
            plan_source=np.array(label),
            plan_e2e_s=np.array([plan_e2e]),
            plan_hash=np.array(sha16(plan_path(gcfg, g, pid))),
            D_fit=np.array([D_fit]),
            robust_records_json=recs,
            weights_huber_fine=aux["huber_fine"],
            weights_huber_coarse=aux["huber_coarse"],
            weights_conf_fine=aux["conf_fine"],
            weights_conf_coarse=aux["conf_coarse"],
            config_json={k: v for k, v in robust_cfg.items() if k != "_cfg"},
        )
        payload.update(tr.as_payload())

        pd = os.path.join(out_root, "predictions", g, pid)
        ld = os.path.join(out_root, "logs")
        os.makedirs(pd, exist_ok=True)
        os.makedirs(ld, exist_ok=True)
        np.savez_compressed(os.path.join(pd, "predictions.npz"),
                            **npz_safe(payload))
        rec = {"group": g, "pair_id": pid, "hashes": hashes,
               "plan_source": label, "new_ot_calls": 0, "new_b2_calls": 0,
               "geometry_updates": len(recs), "walltime_s": wall,
               "plan_e2e_s": plan_e2e, "end_to_end_s": wall + plan_e2e,
               "D_fit": D_fit,
               "geometry_from": "G3 payload of the same pair, "
                                "cross-checked == observation.npz",
               "theta_start": np.asarray(src["theta"]).tolist(),
               "theta_final": theta_new.detach().cpu().numpy().tolist(),
               "delta_theta_absmax": float(np.abs(
                   theta_new.detach().cpu().numpy()
                   - np.asarray(src["theta"], dtype=np.float32)).max()),
               "e_first_last": [recs[0]["E_prev"], recs[-1]["E"]],
               "robust_records": recs}
        with open(os.path.join(ld, f"{g}__{pid}.json"), "w",
                  encoding="utf-8") as f:
            json.dump(rec, f, ensure_ascii=False, indent=1, default=str)
        results[g] = rec

    return {"pair_id": pid, "skipped": False, "groups": results}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/rigid_followup.yaml")
    ap.add_argument("--out", default=None)
    ap.add_argument("--groups", default=",".join(GROUPS))
    ap.add_argument("--pairs", default="all")
    ap.add_argument("--no-skip", action="store_true")
    args = ap.parse_args()

    gcfg = yaml.safe_load(open(args.config, encoding="utf-8"))
    out_root = args.out or gcfg["out"]
    os.makedirs(out_root, exist_ok=True)
    groups = [g.strip() for g in args.groups.split(",") if g.strip()]
    unknown = [g for g in groups if g not in GROUPS]
    if unknown:
        raise SystemExit(f"unknown groups {unknown}; valid {GROUPS}")

    _, cfg = load_p5_config(gcfg["p5_config"])
    robust_cfg = dict(gcfg["robust"])
    robust_cfg["_cfg"] = cfg

    entries = [json.loads(l) for l in open(gcfg["manifest"], encoding="utf-8")
               if l.strip()]
    if args.pairs != "all":
        want = set(args.pairs.split(","))
        entries = [e for e in entries if e["pair_id"] in want]

    hashes = {"geometry_config": sha16(args.config),
              "manifest": sha16(gcfg["manifest"]),
              "p5_config": sha16(gcfg["p5_config"])}
    run_record = {
        "protocol": gcfg["protocol"], "created": gcfg["created"],
        "groups": groups, "pairs": [e["pair_id"] for e in entries],
        "seed": gcfg["seed"], "device": str(DEV),
        "robust": {k: v for k, v in robust_cfg.items() if k != "_cfg"},
        "p5_cfg_weights": {k: cfg[k] for k in ("w_fine", "w_coarse", "lam_geo")},
        "geometry_root": gcfg["geometry_root"],
        "p3_cache_root": gcfg["p3_cache_root"],
        "hashes": hashes, "truth_read_by_runner": False,
        "torch": torch.__version__,
    }
    with open(os.path.join(out_root, "run_record.json"), "w",
              encoding="utf-8") as f:
        json.dump(run_record, f, ensure_ascii=False, indent=1, default=str)

    print(f"[rigid] out={out_root} groups={groups} pairs={len(entries)} "
          f"device={DEV}", flush=True)
    for e in entries:
        t0 = time.perf_counter()
        r = run_pair(e, gcfg, robust_cfg, groups, out_root, hashes,
                     skip=not args.no_skip)
        print(f"[{e['pair_id']}] skip={r['skipped']} "
              f"({time.perf_counter()-t0:.2f}s)", flush=True)
    print("RIGID_RUNNER_DONE", flush=True)


if __name__ == "__main__":
    main()
