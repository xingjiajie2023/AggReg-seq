#!/usr/bin/env python
"""Post-pilot diagnostic: did the learned cost actually CHANGE the plan?

Compares each trained arm's final fine plan against B0 (zero correction) on the
same 12 shift_val pairs. B1's per-column bias may be (nearly) absorbed by the
log-domain Sinkhorn column scaling; this check reports the real solver behaviour
instead of assuming it.
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np
import torch

from aggreg.residual_cost import ResidualCostHead
from eval_p5 import (ARM_MODE, build_caches, load_config, load_head,
                     load_model)
from aggreg.p5_inference import solve_pair_p5


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/p5_cost.yaml")
    ap.add_argument("--root", default="outputs/p5_cost/pilot/seed0")
    ap.add_argument("--out", default="outputs/p5_cost/checks/plan_diffs.json")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    conf, cfg = load_config(args.config)
    model, _ = load_model(f"outputs/{conf['base_checkpoint_arm']}/seed{args.seed}/best.pt")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    caches = build_caches(model, conf["training"]["val_manifest"],
                          conf["training"]["val_feature_pca"], cfg)
    g_dim = caches[0]["o"].source_counts.shape[1]
    eps = model.eps
    b0 = ResidualCostHead(g_dim=g_dim, eps_ot=eps, head_mode="none").to(device)
    base = []
    for c in caches:
        out = solve_pair_p5(model, c["o"], c["fc"], b0, cfg,
                            coarse_lattice=c["clat"], frozen=c["frozen"])
        base.append(out["pi"].detach().cpu().numpy().astype(np.float64))
    R = {}
    for arm in ("b1", "b2", "b3"):
        ck = os.path.join(args.root, arm, "best.pt")
        which = "best"
        if not os.path.exists(ck):
            ck = os.path.join(args.root, arm, "last.pt")
            which = "last"
        head, meta = load_head(ck, ARM_MODE[arm], eps, g_dim, device)
        rows = []
        for i, c in enumerate(caches):
            out = solve_pair_p5(model, c["o"], c["fc"], head, cfg,
                                coarse_lattice=c["clat"], frozen=c["frozen"])
            pi = out["pi"].detach().cpu().numpy().astype(np.float64)
            d = np.abs(pi - base[i])
            dc = out["delta_C_fixed"].detach()
            within_col_std = float(dc.std(dim=0).mean())   # 0 => pure column bias
            rows.append({"pair_id": c["entry"]["pair_id"],
                         "max_abs": float(d.max()),
                         "mean_abs": float(d.mean()),
                         "n_bitwise_neq": int((d != 0).sum()),
                         "delta_C_within_col_std": within_col_std})
        R[arm] = {"checkpoint": ck, "which": which, "head_step": meta["step"],
                  "rows": rows,
                  "max_abs_overall": max(r["max_abs"] for r in rows),
                  "mean_abs_overall": float(np.mean([r["mean_abs"] for r in rows])),
                  "within_col_std_mean": float(np.mean(
                      [r["delta_C_within_col_std"] for r in rows]))}
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    json.dump(R, open(args.out, "w"), indent=1)
    for a, v in R.items():
        print(a, "which", v["which"], "step", v["head_step"],
              "plan max_abs", v["max_abs_overall"],
              "mean_abs", round(v["mean_abs_overall"], 8),
              "delta within-col std", round(v["within_col_std_mean"], 8))


if __name__ == "__main__":
    main()
