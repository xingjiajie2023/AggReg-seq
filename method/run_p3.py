#!/usr/bin/env python
"""P3 runner: three inference modes on frozen checkpoints. Never reads truth.

Modes (all observation-only, equal OT budget for the two feedback baselines):
  native_feedback            3 rounds x 200 Sinkhorn iters  (3 plan solves)
  native_feedback_matched    3 rounds x 400 Sinkhorn iters  (3 plan solves,
                             2x budget -> matches the 6 solves of multi-view)
  shared_transform_multiview 3 rounds x 2 views x 200 iters (6 plan solves)

Saved per (arm, seed, mode, pair):
  predictions.npz   pi, pi_coarse, theta, coords, capacity, config, rounds
  run_record.jsonl  one line: modes, flags, explicit overrides, budgets

Truth is loaded by eval_p3.py only.
"""
from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np
import torch

from aggreg.data.contracts import Observation
from aggreg.data.feature_pca import load_extractor, transform_features
from aggreg.data.nested_builder import load_pair
from aggreg.models.model import AggRegModel
from aggreg.p3_inference import (DEFAULT_CFG, construct_coarse_view,
                                 native_loop, solve_pair)
from aggreg.predict import (checkpoint_uses_feedback, _config_from_checkpoint,
                            load_checkpoint)

DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def build_observation(pair_dir, extractor):
    """Observation tensors + coarse view derived from OBSERVED fine spots only."""
    obs, meta = _load_observation(pair_dir)
    X = obs["source_counts"]
    Y = obs["fine_counts"]
    feats_s = transform_features(X, extractor)
    feats_f = transform_features(Y, extractor)
    o = Observation(
        source_xy=torch.tensor(np.asarray(obs["source_xy"]), dtype=torch.float32),
        target_xy=torch.tensor(np.asarray(obs["fine_xy"]), dtype=torch.float32),
        source_counts=torch.tensor(np.asarray(X.todense()), dtype=torch.float32),
        target_counts=torch.tensor(np.asarray(Y.todense()), dtype=torch.float32),
        source_features=torch.tensor(feats_s, dtype=torch.float32),
        target_features=torch.tensor(feats_f, dtype=torch.float32),
        target_halfwidth=torch.tensor(np.asarray(obs["fine_halfwidth"]), dtype=torch.float32),
        gene_ids=[str(g) for g in np.asarray(obs["gene_ids"])],
        observation_relation="shared_cells_sum",
        source_ids=[str(s) for s in np.asarray(obs["source_ids"])],
    ).to(DEV)
    o.audit_for_prediction()
    # coarse lattice comes from observation.npz: pure platform geometry
    # (grid centres derived from the source bbox), never from truth.
    cv = construct_coarse_view(np.asarray(obs["fine_xy"]),
                               np.asarray(obs["fine_halfwidth"]),
                               Y, merge=DEFAULT_CFG["merge_factor"],
                               coarse_xy=obs.get("coarse_xy"),
                               coarse_halfwidth=obs.get("coarse_halfwidth"))
    import scipy.sparse as sp
    feats_c = transform_features(sp.csr_matrix(cv["counts"]), extractor)
    return o, cv, feats_c, meta, (obs.get("coarse_xy"), obs.get("coarse_halfwidth"))


def _load_observation(pair_dir):
    """Load observation.npz + meta.json WITHOUT supervision.npz."""
    import scipy.sparse as sp
    obs = dict(np.load(os.path.join(pair_dir, "observation.npz")))
    meta = json.load(open(os.path.join(pair_dir, "meta.json")))
    obs["source_counts"] = sp.load_npz(os.path.join(pair_dir, "source_counts.npz"))
    obs["fine_counts"] = sp.load_npz(os.path.join(pair_dir, "fine_counts.npz"))
    return obs, meta


def _t(x):
    return x.detach().cpu().numpy() if torch.is_tensor(x) else x


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest-root", default="outputs/manifests_shift_v0")
    ap.add_argument("--ckpt-root", default="outputs")
    ap.add_argument("--arms", default="a0_capacity,a3_full")
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--modes", default="native_feedback,native_feedback_matched,"
                                       "shared_transform_multiview")
    ap.add_argument("--split", default="shift_val")
    ap.add_argument("--out", required=True)
    ap.add_argument("--consistency-weight", type=float, default=0.0,   # locked on shift_val: best at 0
                    )
    ap.add_argument("--trust-weight", type=float, default=0.01,        # internal optimum on shift_val
                    )
    ap.add_argument("--coarse-weight", type=float, default=0.1,        # locked on shift_val
                    )
    ap.add_argument("--rounds", type=int, default=DEFAULT_CFG["rounds"])
    args = ap.parse_args()

    root = os.path.expanduser(args.manifest_root)
    ex = load_extractor(os.path.join(root, "feature_pca.npz"))
    entries = [json.loads(l) for l in open(os.path.join(root, f"{args.split}.jsonl"))]
    out = os.path.expanduser(args.out)
    os.makedirs(out, exist_ok=True)
    cfg = dict(DEFAULT_CFG, lam_consistency=args.consistency_weight,
               lam_trust=args.trust_weight, w_coarse=args.coarse_weight,
               rounds=args.rounds)

    rec_path = os.path.join(out, "run_record.jsonl")
    rows = []
    for arm in args.arms.split(","):
        for seed in [int(s) for s in args.seeds.split(",")]:
            ck_path = os.path.join(os.path.expanduser(args.ckpt_root), arm,
                                   f"seed{seed}", "best.pt")
            if not os.path.exists(ck_path):
                print("missing", ck_path, flush=True)
                continue
            ck = torch.load(ck_path, map_location="cpu", weights_only=False)
            trained_fb = checkpoint_uses_feedback(ck)
            # The native-feedback baseline is the inference-time feedback path
            # (P2: fb=1 is 36/36 better). For A0 this overrides the trained
            # flag; the override is recorded in run_record.jsonl.
            overrides = [] if trained_fb else ["use_feedback: False -> True"]
            model, _ = load_checkpoint(ck_path, use_feedback=True)
            eff_iters = model.iters
            for mode in args.modes.split(","):
                t0 = time.time()
                for e in entries:
                    o, cv, feats_c, meta, clat = build_observation(e["dir"], ex)
                    if mode == "native_feedback":
                        res = native_loop(model, o, n_rounds=model.n_rounds,
                                          iterations=eff_iters)
                        extra = {"pi_coarse": None, "n_hat_coarse": None}
                    elif mode == "native_feedback_matched":
                        # Equal OT budget: the multi-view mode spends 6 plan
                        # solves (3 rounds x 2 views). Doubling Sinkhorn
                        # iterations is NOT equivalent — measured identical
                        # results (200 vs 400 iters, per-pair bitwise equal)
                        # because the solver is already converged. Spending the
                        # extra solves on more native rounds is the correct
                        # matched-compute baseline.
                        res = native_loop(model, o, n_rounds=model.n_rounds * 2,
                                          iterations=eff_iters)
                        extra = {"pi_coarse": None, "n_hat_coarse": None}
                    elif mode == "shared_transform_multiview":
                        res = solve_pair(model, o, feats_c, cfg, coarse_lattice=clat)
                        extra = {"pi_coarse": res["pi_coarse"],
                                 "n_hat_coarse": res["n_hat_coarse"]}
                    else:
                        raise SystemExit(f"unknown mode {mode}")
                    pd = os.path.join(out, arm, f"seed{seed}", mode, e["pair_id"])
                    os.makedirs(pd, exist_ok=True)
                    payload = dict(
                        pi=_t(res["pi"]).astype(np.float32),
                        pred_xy_warp=_t(res["pred_xy_warp"]),
                        pred_xy_transport=_t(res["pred_xy_transport"]),
                        theta=_t(res["theta"]),
                        n_hat=_t(res["n_hat"]),
                        coord_diag=np.array([meta["diag"]]),
                        mode=np.array(mode), arm=np.array(arm),
                        seed=np.array(seed),
                        ot_calls=np.array([res["ot_calls"]]),
                        walltime=np.array([res["walltime"]]),
                        n_iterations=np.array([res["n_iterations"]]),
                        rounds_json=np.array(json.dumps(res["rounds"])),
                        coarse_parent=cv["parent"],
                        coarse_xy=cv["xy"],
                        coarse_halfwidth=cv["halfwidth"],
                    )
                    if extra["pi_coarse"] is not None:
                        payload["pi_coarse"] = _t(extra["pi_coarse"]).astype(np.float32)
                        payload["n_hat_coarse"] = _t(extra["n_hat_coarse"])
                    np.savez_compressed(os.path.join(pd, "predictions.npz"), **payload)
                    rows.append({"arm": arm, "seed": seed, "mode": mode,
                                 "pair_id": e["pair_id"], "ot_calls": res["ot_calls"],
                                 "walltime": round(res["walltime"], 2),
                                 "final_E": res["rounds"][-1].get("E"),
                                 "final_js": res["rounds"][-1].get("js"),
                                 "backtracks_total": sum(r.get("backtracks", 0)
                                                         for r in res["rounds"])})
                print(f"{arm} s{seed} {mode}: {time.time()-t0:.0f}s", flush=True)
            with open(rec_path, "a") as f:
                f.write(json.dumps({
                    "arm": arm, "seed": seed,
                    "checkpoint": ck_path,
                    "trained_use_feedback": trained_fb,
                    "explicit_overrides": overrides,
                    "config": cfg,
                    "manifest": root, "split": args.split,
                    "n_pairs": len(entries),
                }) + "\n")
    with open(os.path.join(out, "run_rows.jsonl"), "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    print("done ->", out)


if __name__ == "__main__":
    main()
