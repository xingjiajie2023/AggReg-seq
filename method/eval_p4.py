#!/usr/bin/env python
"""P4 evaluation matrix on the identity-shifted validation set.

Arms
  a0_p3                  A0 backbone + locked P3 solver        (10 OT)  teacher
  a3_p3                  A3 backbone + locked P3 solver        (10 OT)  control
  a0_fixed_compressed    fixed gate (g=0.1, eta=1), 6-OT schedule
  a0_learned_full        learned gate, full 10-OT schedule
  a0_learned_compressed  learned gate, 6-OT schedule

Truth is read here and only here.
"""
from __future__ import annotations

import argparse
import csv
import json
import os

import numpy as np
import torch

from aggreg.data.feature_pca import load_extractor
from aggreg.p3_inference import DEFAULT_CFG, solve_pair
from aggreg.p4_student import prepare_state, rollout
from aggreg.predict import load_checkpoint
from aggreg.reliability_gate import ReliabilityGatedUpdate, FixedGate
from run_p3 import build_observation

LOCKED = dict(DEFAULT_CFG, lam_consistency=0.0, w_coarse=0.1, lam_trust=0.01,
              rounds=3)


def load_sup(pair_dir):
    s = dict(np.load(os.path.join(pair_dir, "supervision.npz")))
    return {"gt": torch.tensor(np.asarray(s["gt"]), dtype=torch.float32),
            "spot_of_cell": np.asarray(s["spot_of_cell_fine"]),
            "n_cells": np.asarray(s["n_cells_fine"], dtype=np.float32)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest-root", default="outputs/manifests_shift_v0")
    ap.add_argument("--split", default="shift_val")
    ap.add_argument("--gate-root", default="outputs/p4/gates")
    ap.add_argument("--seed-list", default="0,1,2")
    ap.add_argument("--out", default="outputs/p4/eval")
    ap.add_argument("--skip-a3", action="store_true")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    entries = [json.loads(l) for l in
               open(os.path.join(args.manifest_root, args.split + ".jsonl"))]
    ex = load_extractor(os.path.join(args.manifest_root, "feature_pca.npz"))
    seeds = [int(s) for s in args.seed_list.split(",")]

    rows = []
    for seed in seeds:
        for arm, sched, gate_kind in (
                ("a0_capacity", "p3", "none"),
                ("a0_capacity", "compressed", "fixed"),
                ("a0_capacity", "full", "learned"),
                ("a0_capacity", "compressed", "learned"),
                ("a3_full", "p3", "none")):
            if arm == "a3_full" and args.skip_a3:
                continue
            ck = f"outputs/{arm}/seed{seed}/best.pt"
            model, _ = load_checkpoint(ck, use_feedback=True)
            model.eval()
            for p in model.parameters():
                p.requires_grad_(False)
            gate = None
            tag = f"{arm.replace('_capacity','').replace('_full','')}_s{seed}_{gate_kind}_{sched}"
            if gate_kind == "fixed":
                gate = FixedGate(0.1, 1.0)
            elif gate_kind == "learned":
                gp = os.path.join(args.gate_root, arm, f"seed{seed}", "best.pt")
                if not os.path.exists(gp):
                    print("  skip (no gate):", tag)
                    continue
                gck = torch.load(gp, map_location="cpu", weights_only=False)
                gate = ReliabilityGatedUpdate(coarse_init=gck["coarse_init"])
                gate.load_state_dict(gck["state_dict"])
                gate.to(next(model.parameters()).device)
                gate.eval()
                tag += f"@step{gck['step']}"
            print("==", tag)
            for e in entries:
                o, cv, fc, meta, clat = build_observation(e["dir"], ex)
                sup = load_sup(e["dir"])
                D = float(meta["diag"])
                ctx = prepare_state(model, o, fc, clat, diag=D)
                if sched == "p3":
                    res = solve_pair(model, o, fc, dict(LOCKED), coarse_lattice=clat)
                    warp = res["pred_xy_warp"]
                    transp = res["pred_xy_transport"]
                    pi_f = res["pi"]
                    n_hat = res["n_hat"]
                    ot = res["ot_calls"]
                    wall = res["walltime"]
                    rounds = res["rounds"]
                else:
                    with torch.no_grad():
                        res = rollout(model, ctx, gate, schedule=sched)
                    warp = res["pred_xy_warp"]
                    transp = res["pred_xy_transport"]
                    pi_f = res["pi_f"]
                    n_hat = res["n_hat"]
                    ot = res["ot_calls"]
                    wall = res["walltime"]
                    rounds = res["rounds"]
                cpu = lambda t: t.detach().cpu() if torch.is_tensor(t) else t
                warp, transp, pi_f, n_hat = cpu(warp), cpu(transp), cpu(pi_f), cpu(n_hat)
                ntre = lambda xy: float((torch.linalg.norm(xy - sup["gt"], dim=1) / D).mean())
                p = torch.clamp(pi_f * pi_f.shape[0], min=1e-30)
                acc = float((p.argmax(1).numpy() == sup["spot_of_cell"]).mean())
                row = {
                    "arm": arm, "seed": seed, "schedule": sched,
                    "gate": gate_kind, "pair_id": e["pair_id"],
                    "f_fine": e["f_fine"], "n_source": e["n_cells"],
                    "ntre_warp": ntre(warp), "ntre_transport": ntre(transp),
                    "correspondence_acc": acc,
                    "capacity_mae": float(np.abs(n_hat.numpy()
                                                 - sup["n_cells"]).mean()),
                    "ot_calls": int(ot), "walltime": float(wall),
                    "backtracks": int(sum(r["backtracks"] for r in rounds)),
                    "g_mean": float(np.mean([r.get("g_mean", 0.1) for r in rounds])),
                    "eta_mean": float(np.mean([r.get("eta_mean", 1.0) for r in rounds])),
                    "tag": tag,
                }
                rows.append(row)
                print(f"   {e['pair_id']:<26} warp={row['ntre_warp']:.5f} "
                      f"transp={row['ntre_transport']:.5f} acc={acc:.3f} "
                      f"cap={row['capacity_mae']:.2f} OT={ot}")

    keys = sorted({k for r in rows for k in r})
    with open(os.path.join(args.out, "per_pair.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)

    # aggregate per arm/schedule/gate
    agg = {}
    for r in rows:
        k = (r["arm"], r["schedule"], r["gate"])
        a = agg.setdefault(k, {})
        for m in ("ntre_warp", "ntre_transport", "correspondence_acc",
                  "capacity_mae", "ot_calls", "walltime", "backtracks",
                  "g_mean", "eta_mean"):
            a.setdefault(m, []).append(r[m])
    print("\n=== summary ===")
    print(f"{'arm':<11}{'sched':<11}{'gate':<8}{'warp':>8}{'transp':>8}"
          f"{'acc':>7}{'cap':>7}{'OT':>5}{'wall_s':>8}{'g':>6}{'eta':>6}")
    for k in sorted(agg):
        a = agg[k]
        print(f"{k[0]:<11}{k[1]:<11}{k[2]:<8}"
              f"{np.mean(a['ntre_warp']):>8.4f}{np.mean(a['ntre_transport']):>8.4f}"
              f"{np.mean(a['correspondence_acc']):>7.3f}"
              f"{np.mean(a['capacity_mae']):>7.2f}{np.mean(a['ot_calls']):>5.1f}"
              f"{np.mean(a['walltime']):>8.2f}{np.mean(a['g_mean']):>6.3f}"
              f"{np.mean(a['eta_mean']):>6.2f}")
    json.dump({f"{k[0]}|{k[1]}|{k[2]}": {m: float(np.mean(v)) for m, v in a.items()}
               for k, a in agg.items()},
              open(os.path.join(args.out, "summary.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
