#!/usr/bin/env python
"""P4 ablation: is the learned reliability gate anything more than two scalars?

For each seed we replace the learned gate by a FixedGate whose (g, eta) equal
that seed's learned gate outputs averaged over the 12 shift_val pairs (measured
in outputs/p4/eval/per_pair.csv). If the constant gate reproduces the learned
gate, P4's gain is a global step-size/weight retune, not reliability gating.

Writes to a NEW directory; never touches outputs/p4/eval.
"""
from __future__ import annotations

import argparse
import csv
import json
import os

import numpy as np
import torch

from aggreg.data.feature_pca import load_extractor
from aggreg.p4_student import prepare_state, rollout
from aggreg.predict import load_checkpoint
from aggreg.reliability_gate import ReliabilityGatedUpdate, FixedGate
from eval_p4 import LOCKED, load_sup
from run_p3 import build_observation

# per-seed means of the learned gate on full schedule, from P4 main table
CONST = {
    0: (0.093036, 1.038758),
    1: (0.095389, 1.023465),
    2: (0.091438, 1.051079),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest-root", default="outputs/manifests_shift_v0")
    ap.add_argument("--split", default="shift_val")
    ap.add_argument("--gate-root", default="outputs/p4/gates")
    ap.add_argument("--seed-list", default="0,1,2")
    ap.add_argument("--out", default="outputs/p4/eval_const")
    ap.add_argument("--schedule", default="full", choices=["full", "compressed"])
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    entries = [json.loads(l) for l in
               open(os.path.join(args.manifest_root, args.split + ".jsonl"))]
    ex = load_extractor(os.path.join(args.manifest_root, "feature_pca.npz"))
    seeds = [int(s) for s in args.seed_list.split(",")]
    rows = []
    for seed in seeds:
        ck = f"outputs/a0_capacity/seed{seed}/best.pt"
        model, _ = load_checkpoint(ck, use_feedback=True)
        model.eval()
        for p in model.parameters():
            p.requires_grad_(False)
        gck = torch.load(os.path.join(args.gate_root, "a0_capacity",
                                      f"seed{seed}", "best.pt"),
                         map_location="cpu", weights_only=False)
        learned = ReliabilityGatedUpdate(coarse_init=gck["coarse_init"])
        learned.load_state_dict(gck["state_dict"])
        learned.to(next(model.parameters()).device)
        learned.eval()
        g, eta = CONST[seed]
        gates = {
            "learned": learned,
            "fixed_orig": FixedGate(0.1, 1.0),
            "fixed_matched": FixedGate(g, eta),
        }
        for gn, gate in gates.items():
            print("==", f"seed{seed} {gn}", flush=True)
            for e in entries:
                o, cv, fc, meta, clat = build_observation(e["dir"], ex)
                sup = load_sup(e["dir"])
                ctx = prepare_state(model, o, fc, clat, diag=float(meta["diag"]))
                with torch.no_grad():
                    res = rollout(model, ctx, gate, schedule=args.schedule)
                cpu = lambda t: t.detach().cpu()
                warp, pi_f = cpu(res["pred_xy_warp"]), cpu(res["pi_f"])
                ntre = float((torch.linalg.norm(warp - sup["gt"], dim=1)
                              / float(meta["diag"])).mean())
                p = torch.clamp(pi_f * pi_f.shape[0], min=1e-30)
                acc = float((p.argmax(1).numpy() == sup["spot_of_cell"]).mean())
                rounds = res["rounds"]
                rows.append({
                    "seed": seed, "gate": gn, "pair_id": e["pair_id"],
                    "f_fine": e["f_fine"], "n_source": e["n_cells"],
                    "ntre_warp": ntre,
                    "ntre_transport": float((torch.linalg.norm(
                        cpu(res["pred_xy_transport"]) - sup["gt"], dim=1)
                        / float(meta["diag"])).mean()),
                    "correspondence_acc": acc,
                    "ot_calls": int(res["ot_calls"]),
                    "g_mean": float(np.mean([r.get("g_mean", 0.1) for r in rounds])),
                    "eta_mean": float(np.mean([r.get("eta_mean", 1.0) for r in rounds])),
                })
    keys = sorted({k for r in rows for k in r})
    with open(os.path.join(args.out, "per_pair.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    print("\n=== constant-gate ablation ===")
    for gn in ("fixed_orig", "fixed_matched", "learned"):
        s = [r for r in rows if r["gate"] == gn]
        print(f"{gn:<14} warp={np.mean([r['ntre_warp'] for r in s]):.5f} "
              f"transp={np.mean([r['ntre_transport'] for r in s]):.5f} "
              f"acc={np.mean([r['correspondence_acc'] for r in s]):.3f}")


if __name__ == "__main__":
    main()
