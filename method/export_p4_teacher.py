#!/usr/bin/env python
"""P4 step 1: export locked-P3 teacher trajectories on TRAIN pairs only.

Writes one npz per (arm, seed, pair) with:
  theta_final, pi_final, pi_coarse, theta0, theta_native, config_hash,
  observation_hash, checkpoint_hash, ot_calls

The teacher is the frozen P3 solver with the locked configuration
(lam_consistency=0, w_coarse=0.1, lam_trust=0.01, 3 rounds). z5 / test pairs
are never exported (spec: pseudo-labels only from the original training
regions).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os

import numpy as np
import torch

from aggreg.data.feature_pca import load_extractor
from aggreg.p3_inference import DEFAULT_CFG, solve_pair
from aggreg.predict import load_checkpoint
from run_p3 import build_observation

LOCKED = dict(DEFAULT_CFG, lam_consistency=0.0, w_coarse=0.1, lam_trust=0.01,
              rounds=3)
DEV = torch.device("cpu")


def _hash_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:16]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest-root", default="outputs/manifests_v0")
    ap.add_argument("--split", default="train")
    ap.add_argument("--arms", default="a0_capacity")
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--out", default="outputs/p4/teachers")
    args = ap.parse_args()

    arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    entries = [json.loads(l) for l in
               open(os.path.join(args.manifest_root, args.split + ".jsonl"))]
    ex = load_extractor(os.path.join(args.manifest_root, "feature_pca.npz"))
    cfg_hash = hashlib.sha256(json.dumps(LOCKED, sort_keys=True).encode()).hexdigest()[:16]
    print(f"[export] split={args.split} pairs={len(entries)} cfg_hash={cfg_hash}")

    for arm in arms:
        for seed in seeds:
            ck = f"outputs/{arm}/seed{seed}/best.pt"
            ck_hash = _hash_file(ck)
            model, ckpt = load_checkpoint(ck, use_feedback=True)
            outdir = os.path.join(args.out, arm, f"seed{seed}")
            os.makedirs(outdir, exist_ok=True)
            for e in entries:
                o, cv, fc, meta, clat = build_observation(e["dir"], ex)
                res = solve_pair(model, o, fc, dict(LOCKED), coarse_lattice=clat)
                np.savez_compressed(
                    os.path.join(outdir, f"{e['pair_id']}.npz"),
                    theta=res["theta"].detach().cpu().numpy(),
                    pi_final=res["pi"].detach().cpu().numpy().astype(np.float32),
                    pi_coarse=res["pi_coarse"].detach().cpu().numpy().astype(np.float32),
                    theta0=np.asarray([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]),
                    n_hat=res["n_hat"].detach().cpu().numpy().astype(np.float32),
                    n_hat_coarse=res["n_hat_coarse"].detach().cpu().numpy().astype(np.float32),
                    ls=np.float64(res["ls"]),
                    ot_calls=np.int64(res["ot_calls"]),
                    config_hash=np.array(cfg_hash),
                    checkpoint_hash=np.array(ck_hash),
                    pair_id=np.array(e["pair_id"]),
                )
                print(f"  {arm} s{seed} {e['pair_id']:<24} OT={res['ot_calls']} "
                      f"E={res['rounds'][-1]['E']:.4f} "
                      f"bt={sum(r['backtracks'] for r in res['rounds'])}")
    print("[export] done ->", args.out)


if __name__ == "__main__":
    main()
